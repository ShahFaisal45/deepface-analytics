"""ResNet-18 and EfficientNet-B0 heads for robust age/gender experiments."""

from __future__ import annotations

import torch
from torch import nn
from torchvision import models

MAX_AGE = 116


class RobustAgeGenderModel(nn.Module):
    def __init__(
        self,
        architecture: str,
        task: str,
        age_mode: str = "direct",
        dropout: float = .3,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        if task not in {"age", "gender"}:
            raise ValueError(task)
        if age_mode not in {"direct", "ordinal"}:
            raise ValueError(age_mode)
        self.architecture, self.task, self.age_mode = architecture, task, age_mode
        outputs = 2 if task == "gender" else 1 if age_mode == "direct" else MAX_AGE
        if architecture == "resnet18":
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            self.network = models.resnet18(weights=weights)
            features = self.network.fc.in_features
            self.network.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(features, outputs))
        elif architecture == "efficientnet_b0":
            weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
            self.network = models.efficientnet_b0(weights=weights)
            features = self.network.classifier[-1].in_features
            self.network.classifier = nn.Sequential(
                nn.Dropout(dropout), nn.Linear(features, outputs)
            )
        else:
            raise ValueError(architecture)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        output = self.network(images)
        if self.task == "age" and self.age_mode == "direct":
            return torch.sigmoid(output.squeeze(1)) * MAX_AGE
        return output

    def decode_age(self, output: torch.Tensor) -> torch.Tensor:
        if self.age_mode == "direct":
            return output
        return output.sigmoid().sum(dim=1)

    def freeze_backbone(self) -> None:
        for parameter in self.network.parameters():
            parameter.requires_grad = False
        head = self.network.fc if self.architecture == "resnet18" else self.network.classifier
        for parameter in head.parameters():
            parameter.requires_grad = True

    def unfreeze_final_block(self) -> None:
        self.freeze_backbone()
        block = (
            self.network.layer4
            if self.architecture == "resnet18"
            else self.network.features[-2:]
        )
        for parameter in block.parameters():
            parameter.requires_grad = True


def ordinal_targets(ages: torch.Tensor) -> torch.Tensor:
    thresholds = torch.arange(MAX_AGE, device=ages.device).unsqueeze(0)
    return (ages.unsqueeze(1) > thresholds).float()

