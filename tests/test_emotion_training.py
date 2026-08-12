from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset


from deepface_analytics.models.emotion import (
    BaselineEmotionCNN,
    ResidualEmotionCNN,
    ResNet18Emotion,
)
from deepface_analytics.training.emotion import _run_epoch, class_weights


def test_emotion_model_output_shapes_and_seven_classes() -> None:
    grayscale = torch.randn(2, 1, 48, 48)
    assert BaselineEmotionCNN()(grayscale).shape == (2, 7)
    assert ResidualEmotionCNN()(grayscale).shape == (2, 7)
    assert ResNet18Emotion(pretrained=False)(torch.randn(2, 3, 96, 96)).shape == (2, 7)


def test_weighted_loss_weights_underrepresented_classes_more(tmp_path: Path) -> None:
    labels = np.array([0] * 10 + [1] * 2 + [2] * 10 + [3] * 10 + [4] * 10 + [5] * 10 + [6] * 10)
    splits = np.array(["train"] * len(labels))
    np.save(tmp_path / "labels.npy", labels)
    np.save(tmp_path / "splits.npy", splits)
    weights = class_weights(tmp_path)
    assert weights.shape == (7,)
    assert weights[1] > weights[0]


def test_short_training_smoke_test() -> None:
    images = torch.randn(8, 1, 48, 48)
    labels = torch.tensor([0, 1, 2, 3, 4, 5, 6, 3])
    indices = torch.arange(8)
    loader = DataLoader(TensorDataset(images, labels, indices), batch_size=4)
    model = BaselineEmotionCNN(dropout=0.1)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    metrics = _run_epoch(model, loader, criterion, torch.device("cpu"), optimizer)
    assert np.isfinite(metrics["loss"])
    assert 0 <= metrics["accuracy"] <= 1
    assert 0 <= metrics["macro_f1"] <= 1
