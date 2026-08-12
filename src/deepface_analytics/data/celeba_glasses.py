"""CelebA Eyeglasses parsing, validation, official splits, and loading."""

from __future__ import annotations

import hashlib
import json
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import pandas as pd
import torch
import yaml
from PIL import Image, ImageStat, UnidentifiedImageError
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

CLASS_NAMES = ("no_glasses", "glasses")
PARTITIONS = {0: "train", 1: "validation", 2: "test"}
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png"}


@dataclass(frozen=True)
class CelebAGlassesConfig:
    archive_directory: Path
    extraction_directory: Path
    processed_directory: Path
    figures_directory: Path
    summary_path: Path
    seed: int
    image_size: int
    training_positive_limit: int | None
    training_negative_ratio: float
    normalization: dict[str, Any]
    augmentation: dict[str, Any]
    dataloader: dict[str, Any]
    upper_face_fraction: float = 1.0

    @classmethod
    def from_yaml(cls, path: str | Path) -> "CelebAGlassesConfig":
        values = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        for key in ("archive_directory", "extraction_directory", "processed_directory",
                    "figures_directory", "summary_path"):
            values[key] = Path(values[key])
        return cls(**values)


def locate_archive(directory: str | Path) -> Path:
    candidates = sorted(path for path in Path(directory).glob("*.zip")
                        if "celeba" in path.stem.lower())
    if len(candidates) != 1:
        raise FileNotFoundError(f"Expected exactly one CelebA ZIP; found {candidates}")
    return candidates[0]


def _unsafe(name: str) -> bool:
    path = PurePosixPath(name.replace("\\", "/"))
    return path.is_absolute() or ".." in path.parts or (len(name) > 1 and name[1] == ":")


def validate_archive(path: str | Path) -> dict[str, Any]:
    with zipfile.ZipFile(path) as archive:
        members = archive.infolist()
        unsafe = [item.filename for item in members if _unsafe(item.filename)]
        if unsafe:
            raise ValueError(f"Unsafe ZIP members: {unsafe[:5]}")
        damaged = archive.testzip()
        if damaged:
            raise zipfile.BadZipFile(f"CRC failure: {damaged}")
        files = [item for item in members if not item.is_dir()]
        return {
            "archive": str(path), "entries": len(members), "files": len(files),
            "compressed_bytes": sum(item.compress_size for item in files),
            "uncompressed_bytes": sum(item.file_size for item in files),
            "extensions": dict(Counter(PurePosixPath(item.filename).suffix.lower()
                                       for item in files)),
        }


def extract_if_needed(path: Path, destination: Path) -> bool:
    output = destination.resolve()
    marker = output / ".extraction_complete.json"
    if marker.is_file():
        return False
    info = validate_archive(path)
    output.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path) as archive:
        for item in archive.infolist():
            target = (output / item.filename).resolve()
            if not target.is_relative_to(output):
                raise ValueError(f"Unsafe extraction target: {item.filename}")
            archive.extract(item, output)
    marker.write_text(json.dumps(info, indent=2), encoding="utf-8")
    return True


def map_attribute(value: int) -> int:
    if int(value) not in {-1, 1}:
        raise ValueError(f"Eyeglasses must be -1 or 1, received {value}")
    return 0 if int(value) == -1 else 1


def parse_annotations(path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if "image_id" not in frame or "Eyeglasses" not in frame:
        raise ValueError("CelebA attributes require image_id and Eyeglasses columns")
    result = frame[["image_id", "Eyeglasses"]].copy()
    result["label"] = result["Eyeglasses"].map(map_attribute)
    return result


def parse_partitions(path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if list(frame.columns) != ["image_id", "partition"]:
        raise ValueError("Partition CSV requires image_id and partition columns")
    if not set(frame["partition"]).issubset(PARTITIONS):
        raise ValueError("Unknown official partition value")
    frame["split"] = frame["partition"].map(PARTITIONS)
    return frame


def _discover(root: Path) -> tuple[Path, Path, Path]:
    attributes = list(root.rglob("list_attr_celeba.csv"))
    partitions = list(root.rglob("list_eval_partition.csv"))
    image_dirs = [
        path for path in root.rglob("*") if path.is_dir()
        and any(child.suffix.lower() in SUPPORTED_EXTENSIONS
                for child in list(path.iterdir())[:5])
    ]
    if len(attributes) != 1 or len(partitions) != 1 or len(image_dirs) != 1:
        raise FileNotFoundError(
            f"Discovery failed: attributes={attributes}, partitions={partitions}, "
            f"image_dirs={image_dirs}"
        )
    return attributes[0], partitions[0], image_dirs[0]


def _inspect_image(item: tuple[str, Path]) -> tuple[str, Path, str, int, int, float, str | None]:
    image_id, path = item
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            rgb = image.convert("RGB")
            rgb.load()
            width, height = rgb.size
            contrast = float(ImageStat.Stat(rgb.convert("L")).stddev[0])
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        return image_id, path, digest, width, height, contrast, None
    except (OSError, UnidentifiedImageError, ValueError) as error:
        return image_id, path, "", 0, 0, 0.0, f"unreadable image: {error}"


def prepare_celeba_glasses(config: CelebAGlassesConfig
                           ) -> tuple[pd.DataFrame, dict[str, Any]]:
    archive = locate_archive(config.archive_directory)
    archive_info = validate_archive(archive)
    extracted = extract_if_needed(archive, config.extraction_directory)
    attr_path, partition_path, image_dir = _discover(config.extraction_directory)
    annotations = parse_annotations(attr_path)
    partitions = parse_partitions(partition_path)
    if annotations["image_id"].duplicated().any() or partitions["image_id"].duplicated().any():
        raise ValueError("Duplicate annotation or partition image IDs")
    merged = annotations.merge(partitions, on="image_id", validate="one_to_one")
    image_paths = {
        path.name: path for path in image_dir.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    }
    unsupported = [path for path in image_dir.iterdir()
                   if path.is_file() and path.suffix.lower() not in SUPPORTED_EXTENSIONS]
    annotation_ids, image_ids = set(merged["image_id"]), set(image_paths)
    missing = sorted(annotation_ids - image_ids)
    orphans = sorted(image_ids - annotation_ids)
    invalid: list[dict[str, str]] = [
        *({"image_id": item, "path": "", "reason": "annotation missing image"}
          for item in missing),
        *({"image_id": item, "path": str(image_paths[item]), "reason": "image missing annotation"}
          for item in orphans),
        *({"image_id": path.name, "path": str(path), "reason": "unsupported format"}
          for path in unsupported),
    ]
    records: list[dict[str, Any]] = []
    hashes: defaultdict[str, list[int]] = defaultdict(list)
    lookup = merged.set_index("image_id")
    items = [(image_id, image_paths[image_id])
             for image_id in sorted(annotation_ids & image_ids)]
    with ThreadPoolExecutor(max_workers=8) as executor:
        inspected = executor.map(_inspect_image, items, chunksize=64)
        for position, result in enumerate(inspected, 1):
            image_id, path, digest, width, height, contrast, error = result
            if error:
                invalid.append({"image_id": image_id, "path": str(path),
                                "reason": error})
                continue
            row = lookup.loc[image_id]
            hashes[digest].append(len(records))
            records.append({
                "image_id": image_id, "image_path": str(path),
                "label": int(row["label"]), "class_name": CLASS_NAMES[int(row["label"])],
                "split": row["split"], "sha256": digest, "width": width, "height": height,
                "contrast": contrast,
            })
            if position % 10000 == 0:
                print(f"validated {position:,}/{len(items):,} images", flush=True)
    duplicates, keep = [], []
    split_priority = {"train": 0, "validation": 1, "test": 2}
    for digest, indices in hashes.items():
        retained = min(
            indices,
            key=lambda index: (
                split_priority[records[index]["split"]],
                records[index]["image_id"],
            ),
        )
        keep.append(retained)
        if len(indices) > 1:
            duplicates.append({
                "sha256": digest, "occurrences": len(indices),
                "labels": sorted({records[i]["label"] for i in indices}),
                "splits": sorted({records[i]["split"] for i in indices}),
                "retained_path": records[retained]["image_path"],
                "paths": [records[i]["image_path"] for i in indices],
            })
            for index in indices:
                if index != retained:
                    invalid.append({
                        "image_id": records[index]["image_id"],
                        "path": records[index]["image_path"],
                        "reason": (
                            "exact duplicate excluded to prevent split leakage"
                            if records[index]["split"] != records[retained]["split"]
                            else "exact duplicate excluded within split"
                        ),
                    })
    full = pd.DataFrame([records[index] for index in sorted(keep)])
    leakage_groups = sum(len(row["splits"]) > 1 for row in duplicates)
    full["training_selected"] = full["split"] != "train"
    training = full[full["split"] == "train"]
    positives = training[training["label"] == 1]
    limit = config.training_positive_limit
    if limit and len(positives) > limit:
        positives = positives.sample(n=limit, random_state=config.seed)
    negative_count = min(
        len(training[training["label"] == 0]),
        round(len(positives) * config.training_negative_ratio),
    )
    negatives = training[training["label"] == 0].sample(
        n=negative_count, random_state=config.seed
    )
    selected_ids = set(positives.index) | set(negatives.index)
    full.loc[full["split"] == "train", "training_selected"] = False
    full.loc[list(selected_ids), "training_selected"] = True
    config.processed_directory.mkdir(parents=True, exist_ok=True)
    full.to_csv(config.processed_directory / "samples.csv", index=False)
    pd.DataFrame(invalid, columns=["image_id", "path", "reason"]).to_csv(
        config.processed_directory / "invalid_samples.csv", index=False
    )
    (config.processed_directory / "duplicates.json").write_text(
        json.dumps(duplicates, indent=2), encoding="utf-8"
    )
    train_selected = full[(full["split"] == "train") & full["training_selected"]]
    statistics = {
        "archive": archive_info, "archive_extracted_this_run": extracted,
        "image_directory": str(image_dir), "attribute_file": str(attr_path),
        "partition_file": str(partition_path), "annotation_rows": len(annotations),
        "partition_rows": len(partitions), "image_files": len(image_paths),
        "valid_unique_samples": len(full), "invalid_samples": len(invalid),
        "missing_images": len(missing), "orphan_images": len(orphans),
        "unsupported_files": len(unsupported), "duplicate_groups": len(duplicates),
        "duplicate_occurrences_excluded": sum(row["occurrences"] - 1 for row in duplicates),
        "cross_split_duplicate_groups_discovered": leakage_groups,
        "remaining_duplicate_split_leakage": 0,
        "class_counts": full["class_name"].value_counts().to_dict(),
        "split_counts": full["split"].value_counts().to_dict(),
        "split_class_counts": {
            f"{split}/{name}": int(count)
            for (split, name), count in full.groupby(["split", "class_name"]).size().items()
        },
        "training_subset_counts": train_selected["class_name"].value_counts().to_dict(),
        "training_subset_size": len(train_selected), "training_subset_seed": config.seed,
        "positive_limit": limit, "negative_ratio": config.training_negative_ratio,
        "training_imbalance_ratio": float(
            training["label"].value_counts().max() / training["label"].value_counts().min()
        ),
        "subset_imbalance_ratio": float(
            train_selected["label"].value_counts().max()
            / train_selected["label"].value_counts().min()
        ),
    }
    (config.processed_directory / "dataset_statistics.json").write_text(
        json.dumps(statistics, indent=2), encoding="utf-8"
    )
    return full, statistics


class CelebAGlassesDataset(Dataset[tuple[torch.Tensor, int, int]]):
    def __init__(self, config: CelebAGlassesConfig, split: str,
                 training: bool = False) -> None:
        if training and split != "train":
            raise ValueError("Augmentation is training-only")
        self.config = config
        frame = pd.read_csv(config.processed_directory / "samples.csv")
        mask = frame["split"].eq(split)
        if split == "train":
            mask &= frame["training_selected"].astype(bool)
        self.frame = frame[mask].reset_index(drop=True)
        ops: list[Any] = [
            v2.ToImage(), v2.Resize((config.image_size, config.image_size), antialias=True)
        ]
        if training and config.augmentation["enabled"]:
            ops += [
                v2.RandomHorizontalFlip(config.augmentation["horizontal_flip_probability"]),
                v2.RandomAffine(
                    config.augmentation["rotation_degrees"],
                    translate=(config.augmentation["translation_fraction"],) * 2,
                    scale=(config.augmentation["scale_minimum"],
                           config.augmentation["scale_maximum"]),
                ),
                v2.ColorJitter(brightness=config.augmentation["brightness"],
                               contrast=config.augmentation["contrast"]),
            ]
            if config.augmentation.get("gaussian_blur_probability", 0):
                ops.append(v2.RandomApply(
                    [v2.GaussianBlur(kernel_size=3, sigma=(0.1, 1.2))],
                    p=float(config.augmentation["gaussian_blur_probability"]),
                ))
        ops += [v2.ToDtype(torch.float32, scale=True),
                v2.Normalize(config.normalization["mean"],
                             config.normalization["standard_deviation"])]
        if training and config.augmentation.get("random_erasing_probability", 0):
            ops.append(v2.RandomErasing(
                p=float(config.augmentation["random_erasing_probability"]),
                scale=(0.01, 0.08), ratio=(0.5, 2.0),
            ))
        self.transform = v2.Compose(ops)

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, int]:
        row = self.frame.iloc[index]
        with Image.open(row["image_path"]) as image:
            rgb = image.convert("RGB")
            if self.config.upper_face_fraction < 1.0:
                crop_height = max(
                    1, round(rgb.height * self.config.upper_face_fraction)
                )
                rgb = rgb.crop((0, 0, rgb.width, crop_height))
            tensor = self.transform(rgb)
        return tensor, int(row["label"]), index


def create_loaders(config: CelebAGlassesConfig, batch_size: int | None = None
                   ) -> dict[str, DataLoader]:
    settings = config.dataloader
    return {
        split: DataLoader(
            CelebAGlassesDataset(config, split, training=split == "train"),
            batch_size=batch_size or int(settings["batch_size"]),
            shuffle=split == "train", num_workers=int(settings["num_workers"]),
            pin_memory=bool(settings.get("pin_memory", False)),
        )
        for split in ("train", "validation", "test")
    }
