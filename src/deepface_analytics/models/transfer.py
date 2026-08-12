"""Transfer-learning models with a shared backbone and task-specific heads."""

from __future__ import annotations

import torch
from torch import nn
from torchvision import models

from deepface_analytics.models.custom_cnn import AttributeHead, CustomMultiTaskCNN


class TransferMultiTaskModel(nn.Module):
    def __init__(
        self,
        architecture: str = "resnet18",
        pretrained: bool = True,
        age_bins: int = 101,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        weights = "DEFAULT" if pretrained else None
        if architecture == "resnet18":
            network = models.resnet18(weights=weights)
            feature_count = network.fc.in_features
            network.fc = nn.Identity()
            self._gradcam_layer = network.layer4[-1]
        elif architecture == "resnet50":
            network = models.resnet50(weights=weights)
            feature_count = network.fc.in_features
            network.fc = nn.Identity()
            self._gradcam_layer = network.layer4[-1]
        elif architecture == "efficientnet_v2_s":
            network = models.efficientnet_v2_s(weights=weights)
            feature_count = network.classifier[-1].in_features
            network.classifier = nn.Identity()
            self._gradcam_layer = network.features[-1]
        else:
            raise ValueError(f"Unknown transfer-learning architecture: {architecture}")

        self.architecture = architecture
        self.backbone = network
        self.emotion_head = AttributeHead(feature_count, 7, dropout)
        self.age_head = AttributeHead(feature_count, age_bins, dropout)
        self.gender_head = AttributeHead(feature_count, 2, dropout)
        self.mask_head = AttributeHead(feature_count, 2, dropout)
        self.eyeglasses_head = AttributeHead(feature_count, 2, dropout)

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        features = self.backbone(images)
        return {
            "emotion": self.emotion_head(features),
            "age": self.age_head(features),
            "gender": self.gender_head(features),
            "mask": self.mask_head(features),
            "eyeglasses": self.eyeglasses_head(features),
        }

    def freeze_backbone(self) -> None:
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False

    def unfreeze_backbone(self) -> None:
        for parameter in self.backbone.parameters():
            parameter.requires_grad = True

    @property
    def gradcam_layer(self) -> nn.Module:
        return self._gradcam_layer


def create_model(
    architecture: str,
    pretrained: bool = True,
    age_bins: int = 101,
    dropout: float = 0.3,
) -> nn.Module:
    if architecture == "custom_cnn":
        return CustomMultiTaskCNN(age_bins=age_bins, dropout=dropout)
    return TransferMultiTaskModel(architecture, pretrained, age_bins, dropout)

