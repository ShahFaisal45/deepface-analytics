"""FER2013 archive preparation and PyTorch input pipeline.

The module accepts the original three-column CSV and the common image-folder
layout. Raw data remains unchanged; validated arrays and reports are written to
the processed-data directory.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Iterable

import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

CLASS_NAMES = ("angry", "disgust", "fear", "happy", "sad", "surprise", "neutral")
CLASS_TO_INDEX = {name: index for index, name in enumerate(CLASS_NAMES)}
CSV_SPLITS = {"Training": "train", "PublicTest": "validation", "PrivateTest": "test"}
FOLDER_ALIASES = {
    "angry": "angry",
    "anger": "angry",
    "disgust": "disgust",
    "fear": "fear",
    "happy": "happy",
    "happiness": "happy",
    "sad": "sad",
    "sadness": "sad",
    "surprise": "surprise",
    "neutral": "neutral",
}


@dataclass(frozen=True)
class FER2013Config:
    archive_path: Path
    extraction_directory: Path
    processed_directory: Path
    figures_directory: Path
    summary_path: Path
    image_size: int
    validation_fraction: float
    random_seed: int
    normalization: dict[str, Any]
    augmentation: dict[str, Any]
    dataloader: dict[str, Any]

    @classmethod
    def from_yaml(cls, path: str | Path) -> "FER2013Config":
        with Path(path).open("r", encoding="utf-8") as handle:
            values = yaml.safe_load(handle)
        for key in (
            "archive_path",
            "extraction_directory",
            "processed_directory",
            "figures_directory",
            "summary_path",
        ):
            values[key] = Path(values[key])
        return cls(**values)


@dataclass
class PreparedFER2013:
    images: np.ndarray
    labels: np.ndarray
    splits: np.ndarray
    source_ids: np.ndarray
    hashes: np.ndarray
    invalid_records: list[dict[str, Any]]
    duplicate_records: list[dict[str, Any]]
    source_format: str
    source_path: Path


def inspect_archive(archive_path: str | Path) -> dict[str, Any]:
    """Validate CRCs and reject absolute or path-traversing ZIP members."""
    path = Path(archive_path)
    if not path.is_file():
        raise FileNotFoundError(f"FER2013 archive not found: {path}")
    with zipfile.ZipFile(path) as archive:
        members = archive.infolist()
        unsafe = [
            member.filename
            for member in members
            if _unsafe_archive_name(member.filename)
        ]
        if unsafe:
            raise ValueError(f"Unsafe archive paths detected: {unsafe[:5]}")
        damaged = archive.testzip()
        if damaged is not None:
            raise zipfile.BadZipFile(f"CRC validation failed for {damaged}")
        return {
            "entries": len(members),
            "filenames": [member.filename for member in members],
            "compressed_bytes": sum(member.compress_size for member in members),
            "uncompressed_bytes": sum(member.file_size for member in members),
        }


def _unsafe_archive_name(name: str) -> bool:
    path = PurePosixPath(name.replace("\\", "/"))
    return path.is_absolute() or ".." in path.parts or (len(name) > 1 and name[1] == ":")


def safe_extract(archive_path: str | Path, destination: str | Path) -> list[Path]:
    """Extract a validated ZIP without allowing entries outside destination."""
    inspect_archive(archive_path)
    target = Path(destination).resolve()
    target.mkdir(parents=True, exist_ok=True)
    extracted: list[Path] = []
    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.infolist():
            output = (target / member.filename).resolve()
            if not output.is_relative_to(target):
                raise ValueError(f"Archive entry escapes destination: {member.filename}")
            archive.extract(member, target)
            if not member.is_dir():
                extracted.append(output)
    return extracted


def discover_dataset(root: str | Path) -> tuple[str, Path]:
    """Find an equivalent FER2013 CSV or a train/test image-folder layout."""
    directory = Path(root)
    csv_candidates = sorted(directory.rglob("*.csv"))
    preferred = sorted(csv_candidates, key=lambda path: path.name.lower() != "fer2013.csv")
    for candidate in preferred:
        try:
            columns = set(pd.read_csv(candidate, nrows=2).columns)
        except (OSError, UnicodeDecodeError, pd.errors.ParserError):
            continue
        lowered = {str(column).lower(): str(column) for column in columns}
        if {"emotion", "pixels", "usage"}.issubset(lowered):
            return "csv", candidate

    directories = {path.name.lower(): path for path in directory.rglob("*") if path.is_dir()}
    if "train" in directories and "test" in directories:
        return "folders", directories["train"].parent
    raise ValueError(
        f"No supported FER2013 CSV or train/test image-folder layout found under {directory}"
    )


def prepare_dataset(config: FER2013Config) -> PreparedFER2013:
    safe_extract(config.archive_path, config.extraction_directory)
    source_format, source_path = discover_dataset(config.extraction_directory)
    prepared = (
        _read_csv_dataset(source_path, config.image_size)
        if source_format == "csv"
        else _read_folder_dataset(source_path, config)
    )
    _remove_cross_split_duplicates(prepared)
    return prepared


def _read_csv_dataset(path: Path, image_size: int) -> PreparedFER2013:
    images: list[np.ndarray] = []
    labels: list[int] = []
    splits: list[str] = []
    source_ids: list[str] = []
    hashes: list[str] = []
    invalid: list[dict[str, Any]] = []
    expected_pixels = image_size * image_size

    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError("FER2013 CSV has no header")
        canonical = {name.lower(): name for name in reader.fieldnames}
        missing_columns = {"emotion", "pixels", "usage"}.difference(canonical)
        if missing_columns:
            raise ValueError(f"FER2013 CSV is missing columns: {sorted(missing_columns)}")
        for source_row, row in enumerate(reader, start=2):
            try:
                label = int(row[canonical["emotion"]])
                if label not in range(len(CLASS_NAMES)):
                    raise ValueError(f"emotion label {label} is outside 0-6")
                usage = row[canonical["usage"]].strip()
                if usage not in CSV_SPLITS:
                    raise ValueError(f"unknown Usage value {usage!r}")
                pixels = np.fromstring(row[canonical["pixels"]], dtype=np.int16, sep=" ")
                if pixels.size != expected_pixels:
                    raise ValueError(
                        f"expected {expected_pixels} pixels, decoded {pixels.size}"
                    )
                if np.any((pixels < 0) | (pixels > 255)):
                    raise ValueError("pixel value outside 0-255")
                image = pixels.astype(np.uint8).reshape(image_size, image_size)
            except (TypeError, ValueError) as error:
                invalid.append({"source": f"row:{source_row}", "reason": str(error)})
                continue
            images.append(image)
            labels.append(label)
            splits.append(CSV_SPLITS[usage])
            source_ids.append(f"row:{source_row}")
            hashes.append(hashlib.sha256(image.tobytes()).hexdigest())

    return PreparedFER2013(
        images=np.stack(images),
        labels=np.asarray(labels, dtype=np.int64),
        splits=np.asarray(splits),
        source_ids=np.asarray(source_ids),
        hashes=np.asarray(hashes),
        invalid_records=invalid,
        duplicate_records=_duplicate_report(hashes, labels, splits, source_ids),
        source_format="csv",
        source_path=path,
    )


def _read_folder_dataset(root: Path, config: FER2013Config) -> PreparedFER2013:
    records: list[tuple[np.ndarray, int, str, str, str]] = []
    invalid: list[dict[str, Any]] = []
    for partition in ("train", "test"):
        partition_path = root / partition
        if not partition_path.is_dir():
            raise ValueError(f"Missing folder partition: {partition_path}")
        for class_directory in sorted(path for path in partition_path.iterdir() if path.is_dir()):
            canonical_name = FOLDER_ALIASES.get(class_directory.name.lower())
            if canonical_name is None:
                invalid.append(
                    {"source": str(class_directory), "reason": "unknown class directory"}
                )
                continue
            label = CLASS_TO_INDEX[canonical_name]
            for image_path in sorted(path for path in class_directory.rglob("*") if path.is_file()):
                try:
                    with Image.open(image_path) as image:
                        image.verify()
                    with Image.open(image_path) as image:
                        grayscale = image.convert("L")
                        if grayscale.size != (config.image_size, config.image_size):
                            raise ValueError(
                                f"expected {config.image_size}x{config.image_size}, "
                                f"found {grayscale.width}x{grayscale.height}"
                            )
                        array = np.asarray(grayscale, dtype=np.uint8)
                except (OSError, UnidentifiedImageError, ValueError) as error:
                    invalid.append({"source": str(image_path), "reason": str(error)})
                    continue
                digest = hashlib.sha256(array.tobytes()).hexdigest()
                records.append((array, label, partition, str(image_path), digest))

    train_indices = [index for index, record in enumerate(records) if record[2] == "train"]
    unique_train_hashes: dict[str, int] = {}
    for index in train_indices:
        unique_train_hashes.setdefault(records[index][4], records[index][1])
    group_hashes = list(unique_train_hashes)
    group_labels = [unique_train_hashes[digest] for digest in group_hashes]
    _, validation_hashes = train_test_split(
        group_hashes,
        test_size=config.validation_fraction,
        random_state=config.random_seed,
        stratify=group_labels,
    )
    validation_set = set(validation_hashes)

    images, labels, splits, source_ids, hashes = [], [], [], [], []
    for image, label, original_split, source_id, digest in records:
        split = (
            "validation"
            if original_split == "train" and digest in validation_set
            else original_split
        )
        images.append(image)
        labels.append(label)
        splits.append(split)
        source_ids.append(source_id)
        hashes.append(digest)
    return PreparedFER2013(
        images=np.stack(images),
        labels=np.asarray(labels, dtype=np.int64),
        splits=np.asarray(splits),
        source_ids=np.asarray(source_ids),
        hashes=np.asarray(hashes),
        invalid_records=invalid,
        duplicate_records=_duplicate_report(hashes, labels, splits, source_ids),
        source_format="folders",
        source_path=root,
    )


def _duplicate_report(
    hashes: Iterable[str],
    labels: Iterable[int],
    splits: Iterable[str],
    source_ids: Iterable[str],
) -> list[dict[str, Any]]:
    groups: defaultdict[str, list[tuple[int, str, str]]] = defaultdict(list)
    for digest, label, split, source_id in zip(
        hashes, labels, splits, source_ids, strict=True
    ):
        groups[digest].append((int(label), str(split), str(source_id)))
    return [
        {
            "sha256": digest,
            "occurrences": len(records),
            "labels": sorted({record[0] for record in records}),
            "splits": sorted({record[1] for record in records}),
            "sources": [record[2] for record in records],
        }
        for digest, records in groups.items()
        if len(records) > 1
    ]


def _remove_cross_split_duplicates(prepared: PreparedFER2013) -> None:
    priority = {"train": 0, "validation": 1, "test": 2}
    keep = np.ones(len(prepared.images), dtype=bool)
    indices_by_hash: defaultdict[str, list[int]] = defaultdict(list)
    for index, digest in enumerate(prepared.hashes):
        indices_by_hash[str(digest)].append(index)
    for indices in indices_by_hash.values():
        represented_splits = {str(prepared.splits[index]) for index in indices}
        if len(represented_splits) <= 1:
            continue
        retained_split = min(represented_splits, key=priority.__getitem__)
        for index in indices:
            if prepared.splits[index] != retained_split:
                keep[index] = False
                prepared.invalid_records.append(
                    {
                        "source": str(prepared.source_ids[index]),
                        "reason": (
                            "excluded cross-split duplicate; retained in "
                            f"{retained_split}"
                        ),
                    }
                )
    prepared.images = prepared.images[keep]
    prepared.labels = prepared.labels[keep]
    prepared.splits = prepared.splits[keep]
    prepared.source_ids = prepared.source_ids[keep]
    prepared.hashes = prepared.hashes[keep]


def save_processed_dataset(prepared: PreparedFER2013, directory: str | Path) -> None:
    output = Path(directory)
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / "images.npy", prepared.images)
    np.save(output / "labels.npy", prepared.labels)
    np.save(output / "splits.npy", prepared.splits)
    pd.DataFrame(
        {
            "source_id": prepared.source_ids,
            "split": prepared.splits,
            "emotion": prepared.labels,
            "class_name": [CLASS_NAMES[label] for label in prepared.labels],
            "sha256": prepared.hashes,
        }
    ).to_csv(output / "samples.csv", index=False)
    pd.DataFrame(prepared.invalid_records, columns=["source", "reason"]).to_csv(
        output / "invalid_samples.csv", index=False
    )
    pd.DataFrame(prepared.duplicate_records).to_json(
        output / "duplicates.json", orient="records", indent=2
    )


class FER2013Dataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Load a prepared split and normalize grayscale images on access."""

    def __init__(
        self,
        processed_directory: str | Path,
        split: str,
        config: FER2013Config,
        training: bool = False,
    ) -> None:
        if training and split != "train":
            raise ValueError("Augmentation is only permitted for the training split")
        root = Path(processed_directory)
        images = np.load(root / "images.npy", mmap_mode="r")
        labels = np.load(root / "labels.npy", mmap_mode="r")
        splits = np.load(root / "splits.npy")
        indices = np.flatnonzero(splits == split)
        self.images = images
        self.labels = labels
        self.indices = indices
        self.transform = build_fer2013_transform(config, training)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        source_index = int(self.indices[index])
        image = torch.from_numpy(np.array(self.images[source_index], copy=True)).unsqueeze(0)
        label = torch.tensor(int(self.labels[source_index]), dtype=torch.long)
        return self.transform(image), label


def build_fer2013_transform(config: FER2013Config, training: bool) -> v2.Compose:
    augmentation = config.augmentation
    operations: list[Any] = []
    if training and augmentation["enabled"]:
        operations.extend(
            [
                v2.RandomHorizontalFlip(
                    p=float(augmentation["horizontal_flip_probability"])
                ),
                v2.RandomAffine(
                    degrees=float(augmentation["rotation_degrees"]),
                    translate=(
                        float(augmentation["translation_fraction"]),
                        float(augmentation["translation_fraction"]),
                    ),
                    scale=(
                        float(augmentation["scale_min"]),
                        float(augmentation["scale_max"]),
                    ),
                ),
            ]
        )
    operations.append(v2.ToDtype(torch.float32, scale=True))
    if config.normalization["enabled"]:
        operations.append(
            v2.Normalize(
                mean=[float(config.normalization["mean"])],
                std=[float(config.normalization["standard_deviation"])],
            )
        )
    if training and augmentation["enabled"]:
        operations.append(
            v2.RandomErasing(
                p=float(augmentation["random_erasing_probability"]),
                scale=(0.02, 0.10),
            )
        )
    return v2.Compose(operations)


def create_fer2013_dataloaders(
    config: FER2013Config,
) -> dict[str, DataLoader[tuple[torch.Tensor, torch.Tensor]]]:
    arguments = {
        "batch_size": int(config.dataloader["batch_size"]),
        "num_workers": int(config.dataloader["num_workers"]),
        "pin_memory": bool(config.dataloader["pin_memory"]),
    }
    return {
        split: DataLoader(
            FER2013Dataset(
                config.processed_directory,
                split,
                config,
                training=split == "train",
            ),
            shuffle=split == "train",
            **arguments,
        )
        for split in ("train", "validation", "test")
    }


def dataset_statistics(prepared: PreparedFER2013) -> dict[str, Any]:
    split_counts = Counter(map(str, prepared.splits))
    class_counts = {
        split: {
            CLASS_NAMES[label]: int(
                np.sum((prepared.splits == split) & (prepared.labels == label))
            )
            for label in range(len(CLASS_NAMES))
        }
        for split in ("train", "validation", "test")
    }
    histogram = np.bincount(prepared.images.reshape(-1), minlength=256)
    pixel_values = np.arange(256, dtype=np.float64)
    pixel_count = int(histogram.sum())
    pixel_mean = float(np.dot(histogram, pixel_values) / pixel_count)
    pixel_variance = float(
        np.dot(histogram, np.square(pixel_values - pixel_mean)) / pixel_count
    )
    cumulative = np.cumsum(histogram)
    pixel_median = float(np.searchsorted(cumulative, (pixel_count + 1) // 2))
    excluded_duplicates = sum(
        str(record["reason"]).startswith("excluded cross-split duplicate")
        for record in prepared.invalid_records
    )
    invalid_samples = len(prepared.invalid_records) - excluded_duplicates
    remaining_cross_split_hashes = (
        pd.DataFrame({"sha256": prepared.hashes, "split": prepared.splits})
        .groupby("sha256")["split"]
        .nunique()
        .gt(1)
        .sum()
    )
    return {
        "source_format": prepared.source_format,
        "source_path": str(prepared.source_path),
        "valid_samples": int(len(prepared.images)),
        "invalid_samples": invalid_samples,
        "excluded_cross_split_duplicates": excluded_duplicates,
        "source_samples": int(
            len(prepared.images) + invalid_samples + excluded_duplicates
        ),
        "split_counts": dict(split_counts),
        "class_counts": class_counts,
        "duplicate_groups": len(prepared.duplicate_records),
        "cross_split_duplicate_groups": sum(
            len(record["splits"]) > 1 for record in prepared.duplicate_records
        ),
        "remaining_cross_split_duplicate_hashes": int(remaining_cross_split_hashes),
        "pixel_statistics": {
            "minimum": float(np.flatnonzero(histogram)[0] / 255.0),
            "maximum": float(np.flatnonzero(histogram)[-1] / 255.0),
            "mean": pixel_mean / 255.0,
            "standard_deviation": pixel_variance**0.5 / 255.0,
            "median": pixel_median / 255.0,
        },
        "pixel_histogram": histogram.tolist(),
    }


def write_statistics(statistics: dict[str, Any], directory: str | Path) -> None:
    output = Path(directory)
    output.mkdir(parents=True, exist_ok=True)
    (output / "dataset_statistics.json").write_text(
        json.dumps(statistics, indent=2), encoding="utf-8"
    )
