"""UTKFace archive validation, filename parsing, splitting, and loading."""

from __future__ import annotations

import hashlib
import json
import re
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

FILENAME_PATTERN = re.compile(
    r"^(?P<age>\d{1,3})_(?P<gender>[01])_(?P<race>\d+)_"
    r"(?P<timestamp>[^.]+)(?:\.jpg\.chip)?\.jpg$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class UTKFaceConfig:
    archive_directory: Path
    extraction_directory: Path
    processed_directory: Path
    figures_directory: Path
    summary_path: Path
    canonical_collection: str
    seed: int
    validation_fraction: float
    test_fraction: float
    image_size: int
    normalization: dict[str, Any]
    augmentation: dict[str, Any]
    dataloader: dict[str, Any]

    @classmethod
    def from_yaml(cls, path: str | Path) -> "UTKFaceConfig":
        values = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        for key in (
            "archive_directory",
            "extraction_directory",
            "processed_directory",
            "figures_directory",
            "summary_path",
        ):
            values[key] = Path(values[key])
        return cls(**values)


def locate_archive(directory: str | Path) -> Path:
    candidates = sorted(
        path
        for path in Path(directory).rglob("*.zip")
        if "utkface" in path.name.lower().replace("_", "")
    )
    if not candidates:
        raise FileNotFoundError(f"No UTKFace ZIP found under {directory}")
    if len(candidates) > 1:
        raise ValueError(f"Multiple UTKFace archives found: {candidates}")
    return candidates[0]


def validate_archive(path: str | Path) -> dict[str, Any]:
    archive_path = Path(path)
    with zipfile.ZipFile(archive_path) as archive:
        members = archive.infolist()
        unsafe = [
            member.filename
            for member in members
            if _unsafe_name(member.filename)
        ]
        if unsafe:
            raise ValueError(f"Unsafe ZIP paths: {unsafe[:5]}")
        damaged = archive.testzip()
        if damaged:
            raise zipfile.BadZipFile(f"CRC failure: {damaged}")
        roots = Counter(
            PurePosixPath(member.filename.replace("\\", "/")).parts[0]
            for member in members
            if PurePosixPath(member.filename.replace("\\", "/")).parts
        )
        return {
            "archive": str(archive_path),
            "entries": len(members),
            "compressed_bytes": sum(member.compress_size for member in members),
            "uncompressed_bytes": sum(member.file_size for member in members),
            "top_level_entries": dict(roots),
        }


def _unsafe_name(name: str) -> bool:
    path = PurePosixPath(name.replace("\\", "/"))
    return path.is_absolute() or ".." in path.parts or (len(name) > 1 and name[1] == ":")


def extract_if_needed(path: str | Path, destination: str | Path) -> bool:
    information = validate_archive(path)
    output = Path(destination).resolve()
    marker = output / ".extraction_complete.json"
    if marker.is_file():
        previous = json.loads(marker.read_text(encoding="utf-8"))
        if previous.get("entries") == information["entries"]:
            return False
    output.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path) as archive:
        for member in archive.infolist():
            target = (output / member.filename).resolve()
            if not target.is_relative_to(output):
                raise ValueError(f"ZIP member escaped extraction directory: {member.filename}")
            archive.extract(member, output)
    marker.write_text(json.dumps(information, indent=2), encoding="utf-8")
    return True


def parse_filename(filename: str) -> tuple[int, int]:
    match = FILENAME_PATTERN.match(Path(filename).name)
    if match is None:
        raise ValueError("filename does not match age_gender_race_timestamp.jpg")
    age = int(match.group("age"))
    gender = int(match.group("gender"))
    if not 0 <= age <= 116:
        raise ValueError(f"age outside 0-116: {age}")
    return age, gender


def prepare_utkface(config: UTKFaceConfig) -> tuple[pd.DataFrame, dict[str, Any]]:
    archive = locate_archive(config.archive_directory)
    archive_info = validate_archive(archive)
    extracted = extract_if_needed(archive, config.extraction_directory)
    collection = config.extraction_directory / config.canonical_collection
    if not collection.is_dir():
        matches = [path for path in config.extraction_directory.rglob(config.canonical_collection) if path.is_dir()]
        if len(matches) != 1:
            raise FileNotFoundError(f"Canonical collection not found: {config.canonical_collection}")
        collection = matches[0]

    valid: list[dict[str, Any]] = []
    invalid: list[dict[str, str]] = []
    hash_groups: defaultdict[str, list[int]] = defaultdict(list)
    for image_path in sorted(path for path in collection.rglob("*") if path.is_file()):
        try:
            age, gender = parse_filename(image_path.name)
            with Image.open(image_path) as image:
                image.verify()
            with Image.open(image_path) as image:
                rgb = image.convert("RGB")
                rgb.load()
                digest = hashlib.sha256(rgb.tobytes()).hexdigest()
                width, height = rgb.size
        except (OSError, UnidentifiedImageError, ValueError) as error:
            invalid.append({"path": str(image_path), "reason": str(error)})
            continue
        index = len(valid)
        valid.append(
            {
                "image_path": str(image_path),
                "age": age,
                "gender": gender,
                "sha256": digest,
                "width": width,
                "height": height,
            }
        )
        hash_groups[digest].append(index)

    duplicate_records = []
    keep_indices = []
    for digest, indices in hash_groups.items():
        first = indices[0]
        keep_indices.append(first)
        if len(indices) > 1:
            duplicate_records.append(
                {
                    "sha256": digest,
                    "occurrences": len(indices),
                    "labels": sorted(
                        {(valid[index]["age"], valid[index]["gender"]) for index in indices}
                    ),
                    "paths": [valid[index]["image_path"] for index in indices],
                }
            )
    frame = pd.DataFrame([valid[index] for index in sorted(keep_indices)])
    _assign_splits(frame, config)
    config.processed_directory.mkdir(parents=True, exist_ok=True)
    frame.to_csv(config.processed_directory / "samples.csv", index=False)
    pd.DataFrame(invalid, columns=["path", "reason"]).to_csv(
        config.processed_directory / "invalid_samples.csv", index=False
    )
    pd.DataFrame(duplicate_records).to_json(
        config.processed_directory / "duplicates.json", orient="records", indent=2
    )
    statistics = {
        "archive": archive_info,
        "archive_extracted_this_run": extracted,
        "collection": str(collection),
        "archive_collection_images": archive_info["top_level_entries"].get(
            config.canonical_collection, 0
        ),
        "valid_unique_samples": len(frame),
        "invalid_samples": len(invalid),
        "duplicate_groups": len(duplicate_records),
        "duplicate_occurrences_excluded": sum(
            record["occurrences"] - 1 for record in duplicate_records
        ),
        "split_counts": frame["split"].value_counts().to_dict(),
        "gender_counts": frame["gender"].value_counts().sort_index().to_dict(),
        "age": {
            "minimum": int(frame["age"].min()),
            "maximum": int(frame["age"].max()),
            "mean": float(frame["age"].mean()),
            "median": float(frame["age"].median()),
        },
    }
    (config.processed_directory / "dataset_statistics.json").write_text(
        json.dumps(statistics, indent=2), encoding="utf-8"
    )
    return frame, statistics


def _assign_splits(frame: pd.DataFrame, config: UTKFaceConfig) -> None:
    age_bins = pd.cut(
        frame["age"],
        bins=[-1, 2, 9, 19, 29, 39, 49, 59, 69, 79, 117],
        labels=False,
    )
    strata = frame["gender"].astype(str) + "_" + age_bins.astype(str)
    train_indices, holdout_indices = train_test_split(
        frame.index,
        test_size=config.validation_fraction + config.test_fraction,
        random_state=config.seed,
        stratify=strata,
    )
    holdout = frame.loc[holdout_indices]
    holdout_bins = pd.cut(
        holdout["age"],
        bins=[-1, 2, 9, 19, 29, 39, 49, 59, 69, 79, 117],
        labels=False,
    )
    holdout_strata = holdout["gender"].astype(str) + "_" + holdout_bins.astype(str)
    validation_indices, test_indices = train_test_split(
        holdout_indices,
        test_size=config.test_fraction
        / (config.validation_fraction + config.test_fraction),
        random_state=config.seed,
        stratify=holdout_strata,
    )
    frame["split"] = ""
    frame.loc[train_indices, "split"] = "train"
    frame.loc[validation_indices, "split"] = "validation"
    frame.loc[test_indices, "split"] = "test"


class UTKFaceDataset(Dataset[tuple[torch.Tensor, dict[str, torch.Tensor], int]]):
    def __init__(
        self, config: UTKFaceConfig, split: str, training: bool = False
    ) -> None:
        if training and split != "train":
            raise ValueError("Augmentation is restricted to training")
        frame = pd.read_csv(config.processed_directory / "samples.csv")
        self.frame = frame.loc[frame["split"] == split].reset_index(drop=True)
        operations: list[Any] = [
            v2.ToImage(),
            v2.Resize((config.image_size, config.image_size), antialias=True),
        ]
        if training and config.augmentation["enabled"]:
            jitter = float(config.augmentation["color_jitter"])
            operations.extend(
                [
                    v2.RandomHorizontalFlip(
                        float(config.augmentation["horizontal_flip_probability"])
                    ),
                    v2.RandomAffine(
                        float(config.augmentation["rotation_degrees"]),
                        translate=(
                            float(config.augmentation["translation_fraction"]),
                            float(config.augmentation["translation_fraction"]),
                        ),
                    ),
                    v2.ColorJitter(jitter, jitter, jitter),
                ]
            )
        operations.extend(
            [
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize(
                    config.normalization["mean"],
                    config.normalization["standard_deviation"],
                ),
            ]
        )
        self.transform = v2.Compose(operations)

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, dict[str, torch.Tensor], int]:
        row = self.frame.iloc[index]
        with Image.open(row["image_path"]) as image:
            tensor = self.transform(image.convert("RGB"))
        targets = {
            "age": torch.tensor(float(row["age"]), dtype=torch.float32),
            "gender": torch.tensor(int(row["gender"]), dtype=torch.long),
        }
        return tensor, targets, int(index)


def create_utkface_loaders(config: UTKFaceConfig) -> dict[str, DataLoader]:
    return {
        split: DataLoader(
            UTKFaceDataset(config, split, training=split == "train"),
            batch_size=int(config.dataloader["batch_size"]),
            shuffle=split == "train",
            num_workers=int(config.dataloader["num_workers"]),
        )
        for split in ("train", "validation", "test")
    }
