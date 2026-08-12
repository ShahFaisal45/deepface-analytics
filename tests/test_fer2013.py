from __future__ import annotations

import csv
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch

from deepface_analytics.data.fer2013 import (
    FER2013Config,
    FER2013Dataset,
    discover_dataset,
    inspect_archive,
    prepare_dataset,
)


def _config(tmp_path: Path) -> FER2013Config:
    return FER2013Config(
        archive_path=tmp_path / "fer2013.zip",
        extraction_directory=tmp_path / "raw",
        processed_directory=tmp_path / "processed",
        figures_directory=tmp_path / "figures",
        summary_path=tmp_path / "summary.md",
        image_size=48,
        validation_fraction=0.2,
        random_seed=42,
        normalization={"enabled": True, "mean": 0.5, "standard_deviation": 0.25},
        augmentation={
            "enabled": True,
            "horizontal_flip_probability": 0.5,
            "rotation_degrees": 10,
            "translation_fraction": 0.05,
            "scale_min": 0.9,
            "scale_max": 1.1,
            "random_erasing_probability": 0.1,
        },
        dataloader={"batch_size": 2, "num_workers": 0, "pin_memory": False},
    )


def _write_csv_archive(path: Path) -> None:
    pixels = " ".join(["128"] * 2304)
    malformed = " ".join(["0"] * 20)
    csv_path = path.parent / "source.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["emotion", "pixels", "Usage"])
        writer.writerow([3, pixels, "Training"])
        writer.writerow([3, pixels, "PublicTest"])
        writer.writerow([1, malformed, "PrivateTest"])
    with zipfile.ZipFile(path, "w") as archive:
        archive.write(csv_path, "renamed_fer_data.csv")


def test_archive_validation_and_equivalent_csv_discovery(tmp_path: Path) -> None:
    config = _config(tmp_path)
    _write_csv_archive(config.archive_path)
    information = inspect_archive(config.archive_path)
    assert information["entries"] == 1
    prepared = prepare_dataset(config)
    assert prepared.source_format == "csv"
    assert len(prepared.images) == 1
    assert prepared.splits.tolist() == ["train"]
    assert len(prepared.invalid_records) == 2


def test_archive_rejects_path_traversal(tmp_path: Path) -> None:
    archive_path = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("../escape.csv", "emotion,pixels,Usage")
    with pytest.raises(ValueError, match="Unsafe archive paths"):
        inspect_archive(archive_path)


def test_folder_format_discovery(tmp_path: Path) -> None:
    (tmp_path / "dataset" / "train" / "happy").mkdir(parents=True)
    (tmp_path / "dataset" / "test" / "happy").mkdir(parents=True)
    source_format, root = discover_dataset(tmp_path)
    assert source_format == "folders"
    assert root == tmp_path / "dataset"


def test_prepared_dataset_is_normalized_and_validation_is_deterministic(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    config.processed_directory.mkdir()
    images = np.stack(
        [
            np.full((48, 48), 128, dtype=np.uint8),
            np.full((48, 48), 255, dtype=np.uint8),
        ]
    )
    np.save(config.processed_directory / "images.npy", images)
    np.save(config.processed_directory / "labels.npy", np.array([0, 3]))
    np.save(config.processed_directory / "splits.npy", np.array(["validation", "train"]))

    validation = FER2013Dataset(
        config.processed_directory, "validation", config, training=False
    )
    first_image, first_label = validation[0]
    second_image, second_label = validation[0]
    assert torch.equal(first_image, second_image)
    assert first_image.dtype == torch.float32
    assert first_image.shape == (1, 48, 48)
    assert first_label.item() == second_label.item() == 0

    with pytest.raises(ValueError, match="only permitted"):
        FER2013Dataset(
            config.processed_directory, "validation", config, training=True
        )
