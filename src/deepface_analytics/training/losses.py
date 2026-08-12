"""Loss functions for partially labelled multi-task datasets."""

from __future__ import annotations

import torch
from torch import nn


class MultiTaskLoss(nn.Module):
    def __init__(self, task_weights: dict[str, float] | None = None) -> None:
        super().__init__()
        self.task_weights = task_weights or {
            "emotion": 1.0,
            "age": 0.2,
            "gender": 1.0,
            "mask": 1.0,
            "eyeglasses": 1.0,
        }

    def forward(
        self,
        predictions: dict[str, torch.Tensor],
        labels: dict[str, torch.Tensor],
        valid: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        first = next(iter(predictions.values()))
        total = first.sum() * 0.0
        details: dict[str, float] = {}

        for task in ("emotion", "gender", "mask", "eyeglasses"):
            mask = valid[task].bool()
            if mask.any():
                loss = nn.functional.cross_entropy(
                    predictions[task][mask], labels[task][mask].long()
                )
                total = total + self.task_weights[task] * loss
                details[task] = loss.detach().item()

        mask = valid["age"].bool()
        if mask.any():
            probabilities = predictions["age"][mask].softmax(dim=1)
            ages = torch.arange(
                predictions["age"].shape[1],
                device=predictions["age"].device,
                dtype=probabilities.dtype,
            )
            estimated_age = probabilities @ ages
            loss = nn.functional.smooth_l1_loss(estimated_age, labels["age"][mask].float())
            total = total + self.task_weights["age"] * loss
            details["age"] = loss.detach().item()

        if not details:
            raise ValueError("The batch contains no valid labels")
        return total, details

