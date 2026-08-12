"""Compact, reusable PyTorch training loop."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader

from deepface_analytics.training.losses import MultiTaskLoss


def _move_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        "image": batch["image"].to(device),
        "labels": {name: value.to(device) for name, value in batch["labels"].items()},
        "valid": {name: value.to(device) for name, value in batch["valid"].items()},
    }


def run_epoch(
    model: nn.Module,
    data_loader: DataLoader,
    loss_function: MultiTaskLoss,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict[str, float]:
    is_training = optimizer is not None
    model.train(is_training)
    totals: defaultdict[str, float] = defaultdict(float)
    number_of_batches = 0

    with torch.set_grad_enabled(is_training):
        for original_batch in data_loader:
            batch = _move_batch(original_batch, device)
            predictions = model(batch["image"])
            loss, task_losses = loss_function(predictions, batch["labels"], batch["valid"])
            if is_training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()
            totals["total"] += loss.detach().item()
            for task, task_loss in task_losses.items():
                totals[task] += task_loss
            number_of_batches += 1

    if number_of_batches == 0:
        raise ValueError("The selected dataset split is empty")
    return {name: value / number_of_batches for name, value in totals.items()}


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    device: torch.device,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    patience: int,
    checkpoint_path: str | Path,
) -> list[dict[str, Any]]:
    criterion = MultiTaskLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    best_validation_loss = float("inf")
    stale_epochs = 0
    history: list[dict[str, Any]] = []
    destination = Path(checkpoint_path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        train_metrics = run_epoch(model, train_loader, criterion, device, optimizer)
        validation_metrics = run_epoch(model, validation_loader, criterion, device)
        scheduler.step()
        history.append(
            {"epoch": epoch, "train": train_metrics, "validation": validation_metrics}
        )
        print(
            f"Epoch {epoch:03d} | train {train_metrics['total']:.4f} | "
            f"validation {validation_metrics['total']:.4f}"
        )
        if validation_metrics["total"] < best_validation_loss:
            best_validation_loss = validation_metrics["total"]
            stale_epochs = 0
            torch.save(model.state_dict(), destination)
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                print("Early stopping")
                break
    return history

