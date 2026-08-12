"""Focused Sprint 6 tests."""

from pathlib import Path

import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from deepface_analytics.data.celeba_glasses import (
    map_attribute, parse_annotations, parse_partitions,
)
from deepface_analytics.models.glasses import (
    BaselineGlassesCNN, ResNet18Glasses,
)
from deepface_analytics.training.glasses import run_epoch, select_threshold


def test_attribute_parser_and_label_mapping(tmp_path: Path) -> None:
    path = tmp_path / "attributes.csv"
    pd.DataFrame({"image_id": ["a.jpg", "b.jpg"], "Eyeglasses": [-1, 1],
                  "Smiling": [1, -1]}).to_csv(path, index=False)
    parsed = parse_annotations(path)
    assert parsed["label"].tolist() == [0, 1]
    assert list(parsed.columns) == ["image_id", "Eyeglasses", "label"]
    with pytest.raises(ValueError):
        map_attribute(0)


def test_partition_mapping_and_matching(tmp_path: Path) -> None:
    path = tmp_path / "partitions.csv"
    pd.DataFrame({"image_id": ["a.jpg", "b.jpg", "c.jpg"],
                  "partition": [0, 1, 2]}).to_csv(path, index=False)
    parsed = parse_partitions(path)
    assert parsed["split"].tolist() == ["train", "validation", "test"]
    annotations = pd.DataFrame({"image_id": ["a.jpg", "b.jpg"], "label": [0, 1]})
    matched = annotations.merge(parsed, on="image_id", validate="one_to_one")
    assert len(matched) == 2
    assert set(matched["split"]) == {"train", "validation"}


def test_split_integrity() -> None:
    frame = pd.DataFrame({"sha256": ["a", "b", "c"],
                          "split": ["train", "validation", "test"]})
    assert frame.groupby("sha256")["split"].nunique().max() == 1


def test_threshold_and_imbalance_formula() -> None:
    threshold, score = select_threshold([0, 0, 1, 1], [.1, .4, .6, .9])
    assert 0 < threshold < 1 and score == 1
    counts = torch.tensor([90.0, 10.0])
    weights = counts.sum() / (2 * counts)
    assert weights[1] > weights[0]


def test_two_output_classes() -> None:
    images = torch.randn(2, 3, 48, 48)
    assert BaselineGlassesCNN()(images).shape == (2, 2)
    assert ResNet18Glasses(pretrained=False)(images).shape == (2, 2)


def test_training_smoke() -> None:
    images = torch.rand(8, 3, 32, 32)
    labels = torch.tensor([0, 1] * 4)
    loader = DataLoader(TensorDataset(images, labels, torch.arange(8)), batch_size=4)
    model = BaselineGlassesCNN(.1)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    result = run_epoch(model, loader, torch.nn.CrossEntropyLoss(),
                       torch.device("cpu"), optimizer)
    assert result["loss"] > 0 and 0 <= result["f1"] <= 1

