"""Training utilities for binary face-mask classification."""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import accuracy_score, f1_score
from torch import nn

from deepface_analytics.data.mask import MaskConfig, create_mask_loaders


@dataclass(frozen=True)
class MaskExperimentConfig:
    experiment_name: str
    architecture: str
    dataset_config: Path
    checkpoint_directory: Path
    metrics_directory: Path
    figures_directory: Path
    seed: int
    image_size: int
    batch_size: int
    dropout: float
    optimizer: str
    learning_rate: float
    fine_tune_learning_rate: float
    weight_decay: float
    epochs: int
    frozen_epochs: int
    fine_tune_epochs: int
    scheduler: str
    patience: int
    imbalance_threshold: float

    @classmethod
    def from_yaml(cls, path: str | Path) -> "MaskExperimentConfig":
        values = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        for key in ("dataset_config", "checkpoint_directory", "metrics_directory",
                    "figures_directory"):
            values[key] = Path(values[key])
        return cls(**values)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def build_loaders(config: MaskExperimentConfig) -> dict[str, Any]:
    dataset = MaskConfig.from_yaml(config.dataset_config)
    dataset = replace(
        dataset, image_size=config.image_size,
        dataloader={**dataset.dataloader, "batch_size": config.batch_size},
    )
    return create_mask_loaders(dataset)


def build_mask_loss(dataset_path: Path, imbalance_threshold: float,
                    device: torch.device) -> tuple[nn.CrossEntropyLoss, list[float] | None]:
    config = MaskConfig.from_yaml(dataset_path)
    frame = pd.read_csv(config.processed_directory / "samples.csv")
    counts = np.bincount(frame.loc[frame["split"] == "train", "label"], minlength=2)
    ratio = float(counts.max() / counts.min())
    if ratio < imbalance_threshold:
        return nn.CrossEntropyLoss(), None
    weights = counts.sum() / (2 * counts)
    return nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32,
                                                   device=device)), weights.tolist()


def _optimizer(config: MaskExperimentConfig, model: nn.Module, lr: float) -> Any:
    parameters = [item for item in model.parameters() if item.requires_grad]
    if config.optimizer == "sgd":
        return torch.optim.SGD(parameters, lr=lr, momentum=.9,
                               weight_decay=config.weight_decay)
    return torch.optim.AdamW(parameters, lr=lr, weight_decay=config.weight_decay)


def run_epoch(model: nn.Module, loader: Any, criterion: nn.Module,
              device: torch.device, optimizer: Any | None) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    losses, targets, predictions = [], [], []
    with torch.set_grad_enabled(training):
        for images, labels, _ in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
            losses.append(float(loss.detach()))
            targets.extend(labels.cpu().tolist())
            predictions.extend(logits.argmax(1).detach().cpu().tolist())
    return {
        "loss": float(np.mean(losses)),
        "accuracy": float(accuracy_score(targets, predictions)),
        "f1": float(f1_score(targets, predictions, zero_division=0)),
    }


def train_stage(model: nn.Module, loaders: dict[str, Any],
                config: MaskExperimentConfig, device: torch.device, stage: str,
                epochs: int, learning_rate: float, start_epoch: int,
                history: list[dict[str, Any]], best_score: float,
                resume: bool = False) -> tuple[list[dict[str, Any]], float, int, float]:
    criterion, weights = build_mask_loss(
        config.dataset_config, config.imbalance_threshold, device
    )
    optimizer = _optimizer(config, model, learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    config.checkpoint_directory.mkdir(parents=True, exist_ok=True)
    best_path = config.checkpoint_directory / f"{config.experiment_name}_best.pt"
    last_path = config.checkpoint_directory / f"{config.experiment_name}_last.pt"
    best_epoch, stale = 0, 0
    if resume and last_path.is_file():
        checkpoint = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state"])
        history[:] = checkpoint.get("history", history)
        best_score = float(checkpoint.get("score", best_score))
        start_epoch = int(checkpoint["epoch"])
    started = time.perf_counter()
    for local_epoch in range(1, epochs + 1):
        epoch = start_epoch + local_epoch
        train_metrics = run_epoch(model, loaders["train"], criterion, device, optimizer)
        validation = run_epoch(model, loaders["validation"], criterion, device, None)
        history.append({
            "epoch": epoch, "stage": stage, "train": train_metrics,
            "validation": validation, "learning_rate": optimizer.param_groups[0]["lr"],
        })
        if validation["f1"] > best_score:
            best_score, best_epoch, stale = validation["f1"], epoch, 0
            torch.save({"model_state": model.state_dict(), "epoch": epoch,
                        "score": best_score, "config": asdict(config)}, best_path)
        else:
            stale += 1
        torch.save({
            "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(), "epoch": epoch,
            "score": best_score, "history": history, "class_weights": weights,
            "config": asdict(config),
        }, last_path)
        print(f"{config.experiment_name} epoch {epoch} [{stage}] "
              f"train_loss={train_metrics['loss']:.4f} "
              f"val_loss={validation['loss']:.4f} val_f1={validation['f1']:.4f}",
              flush=True)
        scheduler.step()
        if stale >= config.patience:
            break
    return history, best_score, best_epoch, time.perf_counter() - started


def save_history(config: MaskExperimentConfig, history: list[dict[str, Any]],
                 duration: float, best_epoch: int, best_score: float) -> None:
    config.metrics_directory.mkdir(parents=True, exist_ok=True)
    (config.metrics_directory / f"{config.experiment_name}_history.json").write_text(
        json.dumps({
            "config": asdict(config), "duration_seconds": duration,
            "best_epoch": best_epoch, "best_validation_f1": best_score,
            "history": history,
        }, indent=2, default=str), encoding="utf-8"
    )

