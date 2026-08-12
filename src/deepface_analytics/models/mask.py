"""Binary face-mask classifiers."""

from __future__ import annotations

import torch
from torch import nn
from torchvision import models


class BaselineMaskCNN(nn.Module):
    def __init__(self, dropout: float = 0.3) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.MaxPool2d(2), nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64),
            nn.ReLU(inplace=True), nn.MaxPool2d(2), nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(dropout), nn.Linear(128, 2)
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(images))

    @property
    def gradcam_layer(self) -> nn.Module:
        return self.features[8]


class ResNet18Mask(nn.Module):
    def __init__(self, dropout: float = 0.3, pretrained: bool = True) -> None:
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        self.network = models.resnet18(weights=weights)
        features = self.network.fc.in_features
        self.network.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(features, 2))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.network(images)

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


def create_mask_model(architecture: str, dropout: float, pretrained: bool = True) -> nn.Module:
    if architecture == "baseline":
        return BaselineMaskCNN(dropout)
    if architecture == "resnet18":
        return ResNet18Mask(dropout, pretrained)
    raise ValueError(f"Unknown mask architecture: {architecture}")

