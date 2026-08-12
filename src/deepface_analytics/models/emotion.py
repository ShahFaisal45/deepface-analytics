"""Emotion-only CNN architectures for FER2013 experiments."""

from __future__ import annotations

import torch
from torch import nn
from torchvision import models

NUM_EMOTIONS = 7


class BaselineEmotionCNN(nn.Module):
    """Small conventional CNN intentionally kept as an academic baseline."""

    def __init__(self, dropout: float = 0.3) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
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
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 6 * 6, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, NUM_EMOTIONS),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(images))

    @property
    def gradcam_layer(self) -> nn.Module:
        return self.features[8]


class EmotionResidualBlock(nn.Module):
    def __init__(self, input_channels: int, output_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(input_channels, output_channels, 3, stride, 1, bias=False),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(output_channels, output_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(output_channels),
        )
        self.shortcut = (
            nn.Identity()
            if input_channels == output_channels and stride == 1
            else nn.Sequential(
                nn.Conv2d(input_channels, output_channels, 1, stride, bias=False),
                nn.BatchNorm2d(output_channels),
            )
        )
        self.activation = nn.ReLU(inplace=True)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.activation(self.body(inputs) + self.shortcut(inputs))


class ResidualEmotionCNN(nn.Module):
    """Emotion-only adaptation of the existing custom residual architecture."""

    def __init__(self, dropout: float = 0.3) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            EmotionResidualBlock(32, 64, 2),
            EmotionResidualBlock(64, 64),
            EmotionResidualBlock(64, 128, 2),
            EmotionResidualBlock(128, 128),
            EmotionResidualBlock(128, 256, 2),
            EmotionResidualBlock(256, 256),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, NUM_EMOTIONS),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(images))

    @property
    def gradcam_layer(self) -> nn.Module:
        return self.features[8]


class ResNet18Emotion(nn.Module):
    """ImageNet-pretrained ResNet-18 with a seven-class emotion head."""

    def __init__(self, dropout: float = 0.3, pretrained: bool = True) -> None:
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        self.network = models.resnet18(weights=weights)
        features = self.network.fc.in_features
        self.network.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(features, NUM_EMOTIONS))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.network(images)

    def freeze_backbone(self) -> None:
        for parameter in self.network.parameters():
            parameter.requires_grad = False
        for parameter in self.network.fc.parameters():
            parameter.requires_grad = True

    def unfreeze_final_block(self) -> None:
        self.freeze_backbone()
        for parameter in self.network.layer4.parameters():
            parameter.requires_grad = True

    @property
    def gradcam_layer(self) -> nn.Module:
        return self.network.layer4[-1].conv2


def create_emotion_model(
    architecture: str, dropout: float, pretrained: bool = True
) -> nn.Module:
    if architecture == "baseline":
        return BaselineEmotionCNN(dropout)
    if architecture == "residual":
        return ResidualEmotionCNN(dropout)
    if architecture == "resnet18":
        return ResNet18Emotion(dropout, pretrained)
    raise ValueError(f"Unknown emotion architecture: {architecture}")
