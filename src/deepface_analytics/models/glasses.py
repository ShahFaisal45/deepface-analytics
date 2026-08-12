"""Two-logit CNN and ResNet-18 models for eyeglasses detection."""

from __future__ import annotations

from deepface_analytics.models.mask import BaselineMaskCNN, ResNet18Mask


class BaselineGlassesCNN(BaselineMaskCNN):
    """CPU-friendly conventional binary classifier."""


class ResNet18Glasses(ResNet18Mask):
    """ImageNet-pretrained transfer-learning classifier."""


def create_glasses_model(architecture: str, dropout: float,
                         pretrained: bool = True):
    if architecture == "baseline":
        return BaselineGlassesCNN(dropout)
    if architecture == "resnet18":
        return ResNet18Glasses(dropout, pretrained)
    raise ValueError(f"Unknown glasses architecture: {architecture}")

