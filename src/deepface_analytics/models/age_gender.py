"""Task-specific baseline and ResNet-18 models for UTKFace."""

from __future__ import annotations

import torch
from torch import nn
from torchvision import models


class BaselineAgeGenderCNN(nn.Module):
    def __init__(self, task: str, dropout: float = 0.3) -> None:
        super().__init__()
        if task not in {"age", "gender"}:
            raise ValueError(f"Unsupported task: {task}")
        self.task = task
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, 2 if task == "gender" else 1),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        output = self.head(self.features(images))
        return (
            output
            if self.task == "gender"
            else torch.sigmoid(output.squeeze(1)) * 116.0
        )

    @property
    def gradcam_layer(self) -> nn.Module:
        return self.features[8]


class ResNet18AgeGender(nn.Module):
    def __init__(self, task: str, dropout: float = 0.3, pretrained: bool = True) -> None:
        super().__init__()
        if task not in {"age", "gender"}:
            raise ValueError(f"Unsupported task: {task}")
        self.task = task
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        self.network = models.resnet18(weights=weights)
        features = self.network.fc.in_features
        self.network.fc = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(features, 2 if task == "gender" else 1)
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        output = self.network(images)
        return (
            output
            if self.task == "gender"
            else torch.sigmoid(output.squeeze(1)) * 116.0
        )

    def freeze_backbone(self) -> None:
        for parameter in self.network.parameters():
            parameter.requires_grad = False
        for parameter in self.network.fc.parameters():
            parameter.requires_grad = True

    def unfreeze_layer4(self) -> None:
        self.freeze_backbone()
        for parameter in self.network.layer4.parameters():
            parameter.requires_grad = True

    @property
    def gradcam_layer(self) -> nn.Module:
        return self.network.layer4[-1].conv2


def create_age_gender_model(
    architecture: str, task: str, dropout: float, pretrained: bool = True
) -> nn.Module:
    if architecture == "baseline":
        return BaselineAgeGenderCNN(task, dropout)
    if architecture == "resnet18":
        return ResNet18AgeGender(task, dropout, pretrained)
    raise ValueError(f"Unknown architecture: {architecture}")
