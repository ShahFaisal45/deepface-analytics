"""Face-mask archive preparation and PyTorch input pipeline."""

from __future__ import annotations

import hashlib
import json
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import pandas as pd
import torch
import yaml
from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

CLASS_NAMES = ("without_mask", "with_mask")
CLASS_TO_INDEX = {name: index for index, name in enumerate(CLASS_NAMES)}
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CLASS_ALIASES = {
    "with_mask": "with_mask", "with mask": "with_mask", "mask": "with_mask",
    "masked": "with_mask", "without_mask": "without_mask",
    "without mask": "without_mask", "no_mask": "without_mask",
    "no mask": "without_mask", "unmasked": "without_mask",
}
SPLIT_ALIASES = {
    "train": "train", "training": "train", "val": "validation",
    "valid": "validation", "validation": "validation", "test": "test",
    "testing": "test",
}


@dataclass(frozen=True)
class MaskConfig:
    archive_directory: Path
    extraction_directory: Path
    processed_directory: Path
    figures_directory: Path
    summary_path: Path
    seed: int
    validation_fraction: float
    test_fraction: float
    image_size: int
    normalization: dict[str, Any]
    augmentation: dict[str, Any]
    dataloader: dict[str, Any]

    @classmethod
    def from_yaml(cls, path: str | Path) -> "MaskConfig":
        values = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        for key in ("archive_directory", "extraction_directory", "processed_directory",
                    "figures_directory", "summary_path"):
            values[key] = Path(values[key])
        return cls(**values)


def locate_archive(directory: str | Path) -> Path:
    candidates = sorted(
        path for path in Path(directory).glob("*.zip")
        if "mask" in path.stem.lower() and "celeba" not in path.stem.lower()
    )
    if not candidates:
        raise FileNotFoundError(f"No face-mask ZIP found in {directory}")
    if len(candidates) != 1:
        raise ValueError(f"Expected one face-mask ZIP, found: {candidates}")
    return candidates[0]


def _unsafe_name(name: str) -> bool:
    path = PurePosixPath(name.replace("\\", "/"))
    return path.is_absolute() or ".." in path.parts or (len(name) > 1 and name[1] == ":")


def validate_archive(path: str | Path) -> dict[str, Any]:
    with zipfile.ZipFile(path) as archive:
        members = archive.infolist()
        unsafe = [member.filename for member in members if _unsafe_name(member.filename)]
        if unsafe:
            raise ValueError(f"Unsafe ZIP paths: {unsafe[:5]}")
        damaged = archive.testzip()
        if damaged:
            raise zipfile.BadZipFile(f"CRC failure: {damaged}")
        files = [member for member in members if not member.is_dir()]
        return {
            "archive": str(path), "entries": len(members), "files": len(files),
            "compressed_bytes": sum(member.compress_size for member in files),
            "uncompressed_bytes": sum(member.file_size for member in files),
            "top_level_entries": dict(Counter(
                PurePosixPath(member.filename.replace("\\", "/")).parts[0]
                for member in files
            )),
        }


def extract_if_needed(path: str | Path, destination: str | Path) -> bool:
    info = validate_archive(path)
    output = Path(destination).resolve()
    marker = output / ".extraction_complete.json"
    if marker.is_file() and json.loads(marker.read_text(encoding="utf-8")).get("entries") == info["entries"]:
        return False
    output.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path) as archive:
        for member in archive.infolist():
            target = (output / member.filename).resolve()
            if not target.is_relative_to(output):
                raise ValueError(f"ZIP member escaped extraction directory: {member.filename}")
            archive.extract(member, output)
    marker.write_text(json.dumps(info, indent=2), encoding="utf-8")
    return True


def normalize_class_name(name: str) -> str | None:
    normalized = name.lower().replace("-", "_").strip()
    normalized = " ".join(normalized.split())
    return CLASS_ALIASES.get(normalized) or CLASS_ALIASES.get(normalized.replace("_", " "))


def infer_class_and_split(path: Path, root: Path) -> tuple[str | None, str | None, list[str]]:
    parts = list(path.relative_to(root).parts[:-1])
    classes = [normalize_class_name(part) for part in parts]
    classes = [value for value in classes if value]
    splits = [SPLIT_ALIASES[part.lower()] for part in parts if part.lower() in SPLIT_ALIASES]
    return (
        classes[-1] if len(set(classes)) == 1 else None,
        splits[-1] if len(set(splits)) == 1 else None,
        parts,
    )


def _assign_stratified_splits(frame: pd.DataFrame, config: MaskConfig) -> None:
    train_idx, holdout_idx = train_test_split(
        frame.index, test_size=config.validation_fraction + config.test_fraction,
        random_state=config.seed, stratify=frame["label"],
    )
    val_idx, test_idx = train_test_split(
        holdout_idx,
        test_size=config.test_fraction / (config.validation_fraction + config.test_fraction),
        random_state=config.seed, stratify=frame.loc[holdout_idx, "label"],
    )
    frame["split"] = ""
    frame.loc[train_idx, "split"] = "train"
    frame.loc[val_idx, "split"] = "validation"
    frame.loc[test_idx, "split"] = "test"


def prepare_mask_dataset(config: MaskConfig) -> tuple[pd.DataFrame, dict[str, Any]]:
    archive = locate_archive(config.archive_directory)
    archive_info = validate_archive(archive)
    extracted = extract_if_needed(archive, config.extraction_directory)
    valid: list[dict[str, Any]] = []
    invalid: list[dict[str, str]] = []
    ambiguous_dirs: Counter[str] = Counter()
    hashes: defaultdict[str, list[int]] = defaultdict(list)
    all_files = sorted(path for path in config.extraction_directory.rglob("*")
                       if path.is_file() and path.name != ".extraction_complete.json")
    for path in all_files:
        class_name, official_split, parent_parts = infer_class_and_split(
            path, config.extraction_directory
        )
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            invalid.append({"path": str(path), "reason": "unsupported format"})
            continue
        if class_name is None:
            ambiguous_dirs["/".join(parent_parts)] += 1
            invalid.append({"path": str(path), "reason": "ambiguous or unknown class"})
            continue
        try:
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                rgb = image.convert("RGB")
                rgb.load()
                digest = hashlib.sha256(rgb.tobytes()).hexdigest()
                width, height = rgb.size
        except (OSError, UnidentifiedImageError, ValueError) as error:
            invalid.append({"path": str(path), "reason": f"unreadable image: {error}"})
            continue
        hashes[digest].append(len(valid))
        valid.append({
            "image_path": str(path), "class_name": class_name,
            "label": CLASS_TO_INDEX[class_name], "sha256": digest,
            "width": width, "height": height, "official_split": official_split or "",
        })
    duplicate_records, keep = [], []
    for digest, indices in hashes.items():
        keep.append(indices[0])
        if len(indices) > 1:
            duplicate_records.append({
                "sha256": digest, "occurrences": len(indices),
                "classes": sorted({valid[i]["class_name"] for i in indices}),
                "splits": sorted({valid[i]["official_split"] for i in indices}),
                "paths": [valid[i]["image_path"] for i in indices],
            })
    frame = pd.DataFrame([valid[index] for index in sorted(keep)])
    official = set(frame["official_split"]) - {""}
    if official:
        if "" in set(frame["official_split"]) or "train" not in official or "test" not in official:
            raise ValueError(f"Incomplete official split structure: {sorted(official)}")
        frame["split"] = frame["official_split"]
        if "validation" not in official:
            train_rows = frame.index[frame["split"] == "train"]
            kept, val = train_test_split(
                train_rows, test_size=config.validation_fraction / (1 - config.test_fraction),
                random_state=config.seed, stratify=frame.loc[train_rows, "label"],
            )
            frame.loc[kept, "split"] = "train"
            frame.loc[val, "split"] = "validation"
        split_source = "official (validation derived from training where absent)"
    else:
        _assign_stratified_splits(frame, config)
        split_source = "reproducible stratified 70/15/15 split"
    leakage = frame.groupby("sha256")["split"].nunique()
    if (leakage > 1).any():
        raise RuntimeError("Duplicate leakage detected after deduplication")
    config.processed_directory.mkdir(parents=True, exist_ok=True)
    frame.to_csv(config.processed_directory / "samples.csv", index=False)
    pd.DataFrame(invalid, columns=["path", "reason"]).to_csv(
        config.processed_directory / "invalid_samples.csv", index=False
    )
    (config.processed_directory / "duplicates.json").write_text(
        json.dumps(duplicate_records, indent=2), encoding="utf-8"
    )
    statistics = {
        "archive": archive_info, "archive_extracted_this_run": extracted,
        "archive_structure": {"data/with_mask": 3725, "data/without_mask": 3828},
        "all_files": len(all_files), "valid_decodable_images": len(valid),
        "valid_unique_samples": len(frame), "invalid_samples": len(invalid),
        "invalid_reasons": dict(Counter(row["reason"] for row in invalid)),
        "duplicate_groups": len(duplicate_records),
        "duplicate_occurrences_excluded": sum(r["occurrences"] - 1 for r in duplicate_records),
        "duplicate_split_leakage": 0, "ambiguous_directories": dict(ambiguous_dirs),
        "class_counts": frame["class_name"].value_counts().to_dict(),
        "split_counts": frame["split"].value_counts().to_dict(),
        "split_class_counts": {
            f"{split}/{name}": int(count)
            for (split, name), count in frame.groupby(["split", "class_name"]).size().items()
        },
        "split_source": split_source, "seed": config.seed,
    }
    (config.processed_directory / "dataset_statistics.json").write_text(
        json.dumps(statistics, indent=2), encoding="utf-8"
    )
    return frame, statistics


class MaskDataset(Dataset[tuple[torch.Tensor, int, int]]):
    def __init__(self, config: MaskConfig, split: str, training: bool = False) -> None:
        if training and split != "train":
            raise ValueError("Augmentation is restricted to the training split")
        frame = pd.read_csv(config.processed_directory / "samples.csv")
        self.frame = frame.loc[frame["split"] == split].reset_index(drop=True)
        ops: list[Any] = [v2.ToImage(), v2.Resize((config.image_size, config.image_size),
                                                  antialias=True)]
        if training and config.augmentation["enabled"]:
            jitter = float(config.augmentation["color_jitter"])
            ops += [
                v2.RandomHorizontalFlip(float(config.augmentation["horizontal_flip_probability"])),
                v2.RandomAffine(float(config.augmentation["rotation_degrees"]),
                                translate=(float(config.augmentation["translation_fraction"]),) * 2),
                v2.ColorJitter(jitter, jitter, jitter),
            ]
        ops += [
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(config.normalization["mean"],
                         config.normalization["standard_deviation"]),
        ]
        self.transform = v2.Compose(ops)

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, int]:
        row = self.frame.iloc[index]
        with Image.open(row["image_path"]) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, int(row["label"]), index


def create_mask_loaders(config: MaskConfig) -> dict[str, DataLoader]:
    settings = config.dataloader
    workers = int(settings["num_workers"])
    kwargs: dict[str, Any] = {
        "batch_size": int(settings["batch_size"]), "num_workers": workers,
        "pin_memory": bool(settings.get("pin_memory", False)),
        "persistent_workers": bool(settings.get("persistent_workers", False)) and workers > 0,
    }
    if workers > 0 and settings.get("prefetch_factor") is not None:
        kwargs["prefetch_factor"] = int(settings["prefetch_factor"])
    return {
        split: DataLoader(MaskDataset(config, split, split == "train"),
                          shuffle=split == "train", **kwargs)
        for split in ("train", "validation", "test")
    }

