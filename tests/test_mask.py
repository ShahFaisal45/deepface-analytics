"""Focused tests for Sprint 5 face-mask functionality."""

from dataclasses import replace
from pathlib import Path
import zipfile

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset

from deepface_analytics.data.mask import (
    MaskConfig, MaskDataset, _assign_stratified_splits, infer_class_and_split,
    normalize_class_name, validate_archive,
)
from deepface_analytics.models.mask import BaselineMaskCNN, ResNet18Mask
from deepface_analytics.training.mask import build_mask_loss, run_epoch


def test_archive_validation_and_class_parsing(tmp_path: Path) -> None:
    archive = tmp_path / "mask.zip"
    with zipfile.ZipFile(archive, "w") as output:
        output.writestr("data/with_mask/example.jpg", b"example")
    info = validate_archive(archive)
    assert info["files"] == 1
    root = tmp_path / "root"
    class_name, split, _ = infer_class_and_split(
        root / "train" / "without_mask" / "a.jpg", root
    )
    assert (class_name, split) == ("without_mask", "train")
    assert normalize_class_name("With-Mask") == "with_mask"
    assert normalize_class_name("unknown") is None


def test_split_reproducibility_and_duplicate_leakage_prevention() -> None:
    original = pd.DataFrame({
        "label": [0, 1] * 50,
        "sha256": [f"hash-{index}" for index in range(100)],
    })
    config = MaskConfig(
        Path("."), Path("."), Path("."), Path("."), Path("summary.md"), 42,
        .15, .15, 64, {"mean": [0, 0, 0], "standard_deviation": [1, 1, 1]},
        {"enabled": False}, {"batch_size": 8, "num_workers": 0},
    )
    first, second = original.copy(), original.copy()
    _assign_stratified_splits(first, config)
    _assign_stratified_splits(second, config)
    assert first["split"].tolist() == second["split"].tolist()
    assert first.groupby("sha256")["split"].nunique().max() == 1
    assert first["split"].value_counts().to_dict() == {
        "train": 70, "validation": 15, "test": 15
    }


def test_models_have_two_outputs() -> None:
    images = torch.randn(2, 3, 64, 64)
    assert BaselineMaskCNN()(images).shape == (2, 2)
    assert ResNet18Mask(pretrained=False)(images).shape == (2, 2)


def test_conditional_weighted_loss(tmp_path: Path) -> None:
    processed = tmp_path / "processed"
    processed.mkdir()
    pd.DataFrame({"split": ["train"] * 10, "label": [0] * 8 + [1] * 2}).to_csv(
        processed / "samples.csv", index=False
    )
    config_path = tmp_path / "mask.yaml"
    config_path.write_text(
        f"""archive_directory: {tmp_path.as_posix()}
extraction_directory: {tmp_path.as_posix()}
processed_directory: {processed.as_posix()}
figures_directory: {tmp_path.as_posix()}
summary_path: {(tmp_path / "summary.md").as_posix()}
seed: 42
validation_fraction: 0.15
test_fraction: 0.15
image_size: 64
normalization: {{mean: [0, 0, 0], standard_deviation: [1, 1, 1]}}
augmentation: {{enabled: false}}
dataloader: {{batch_size: 2, num_workers: 0}}
""", encoding="utf-8",
    )
    criterion, weights = build_mask_loss(config_path, 1.5, torch.device("cpu"))
    assert weights is not None and weights[1] > weights[0]
    assert criterion.weight is not None


def test_short_training_smoke() -> None:
    torch.manual_seed(42)
    images = torch.rand(8, 3, 32, 32)
    labels = torch.tensor([0, 1] * 4)
    indices = torch.arange(8)
    loader = DataLoader(TensorDataset(images, labels, indices), batch_size=4)
    model = BaselineMaskCNN(dropout=0.1)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    metrics = run_epoch(model, loader, criterion, torch.device("cpu"), optimizer)
    assert metrics["loss"] > 0
    assert 0 <= metrics["f1"] <= 1

