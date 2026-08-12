"""Training and evaluation image augmentation."""

from __future__ import annotations

import torch
from torchvision.transforms import v2


def build_transforms(image_size: int, training: bool) -> v2.Compose:
    operations: list = [v2.ToImage(), v2.Resize((image_size, image_size), antialias=True)]
    if training:
        operations.extend(
            [
                v2.RandomHorizontalFlip(p=0.5),
                v2.RandomRotation(10),
                v2.RandomResizedCrop(
                    (image_size, image_size), scale=(0.85, 1.0), ratio=(0.95, 1.05)
                ),
                v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15, hue=0.03),
                v2.RandomApply([v2.GaussianBlur(3)], p=0.1),
            ]
        )
    operations.extend(
        [
            v2.ToDtype(dtype=torch.float32, scale=True),
            v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    return v2.Compose(operations)
