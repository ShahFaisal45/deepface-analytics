"""Custom residual CNN for the five facial-analysis tasks."""

from __future__ import annotations

import torch
from torch import nn


class ResidualBlock(nn.Module):
    def __init__(self, input_channels: int, output_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.layers = nn.Sequential(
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
        return self.activation(self.layers(inputs) + self.shortcut(inputs))


class AttributeHead(nn.Module):
    def __init__(self, input_features: int, output_features: int, dropout: float) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_features, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, output_features),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.layers(features)


class CustomMultiTaskCNN(nn.Module):
    """Readable custom CNN with a shared encoder and five independent heads."""

    def __init__(self, age_bins: int = 101, dropout: float = 0.3) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            ResidualBlock(32, 64, stride=2),
            ResidualBlock(64, 64),
            ResidualBlock(64, 128, stride=2),
            ResidualBlock(128, 128),
            ResidualBlock(128, 256, stride=2),
            ResidualBlock(256, 256),
            ResidualBlock(256, 512, stride=2),
            nn.AdaptiveAvgPool2d(1),
        )
        self.emotion_head = AttributeHead(512, 7, dropout)
        self.age_head = AttributeHead(512, age_bins, dropout)
        self.gender_head = AttributeHead(512, 2, dropout)
        self.mask_head = AttributeHead(512, 2, dropout)
        self.eyeglasses_head = AttributeHead(512, 2, dropout)

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        features = self.features(images).flatten(1)
        return {
            "emotion": self.emotion_head(features),
            "age": self.age_head(features),
            "gender": self.gender_head(features),
            "mask": self.mask_head(features),
            "eyeglasses": self.eyeglasses_head(features),
        }

    @property
    def gradcam_layer(self) -> nn.Module:
        return self.features[-2]

