"""Training loop and validation-threshold selection for CelebA Eyeglasses."""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from sklearn.metrics import accuracy_score, f1_score
from torch import nn

from deepface_analytics.data.celeba_glasses import (
    CelebAGlassesConfig, create_loaders,
)


@dataclass(frozen=True)
class GlassesExperimentConfig:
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
    learning_rate: float
    fine_tune_learning_rate: float
    weight_decay: float
    epochs: int
    frozen_epochs: int
    fine_tune_epochs: int
    patience: int

    @classmethod
    def from_yaml(cls, path: str | Path) -> "GlassesExperimentConfig":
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


def experiment_loaders(config: GlassesExperimentConfig) -> dict[str, Any]:
    dataset = CelebAGlassesConfig.from_yaml(config.dataset_config)
    dataset = replace(dataset, image_size=config.image_size)
    return create_loaders(dataset, config.batch_size)


def training_class_weights(config_path: Path) -> torch.Tensor:
    """Weights based strictly on the persisted selected training labels."""
    config = CelebAGlassesConfig.from_yaml(config_path)
    import pandas as pd
    frame = pd.read_csv(config.processed_directory / "samples.csv")
    rows = frame[(frame["split"] == "train") & frame["training_selected"].astype(bool)]
    counts = np.bincount(rows["label"].to_numpy(), minlength=2)
    return torch.tensor(counts.sum() / (2 * counts), dtype=torch.float32)


def run_epoch(model: nn.Module, loader: Any, criterion: nn.Module,
              device: torch.device, optimizer: Any | None,
              collect_scores: bool = False) -> dict[str, Any]:
    training = optimizer is not None
    model.train(training)
    losses, targets, predictions, scores = [], [], [], []
    with torch.set_grad_enabled(training):
        for images, labels, _ in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5)
                optimizer.step()
            probability = logits.softmax(1)[:, 1]
            losses.append(float(loss.detach()))
            targets.extend(labels.cpu().tolist())
            scores.extend(probability.detach().cpu().tolist())
            predictions.extend((probability >= .5).long().cpu().tolist())
    result: dict[str, Any] = {
        "loss": float(np.mean(losses)),
        "accuracy": float(accuracy_score(targets, predictions)),
        "f1": float(f1_score(targets, predictions, zero_division=0)),
    }
    if collect_scores:
        result["targets"], result["scores"] = targets, scores
    return result


def select_threshold(targets: list[int], scores: list[float]) -> tuple[float, float]:
    """Maximize positive F1 using validation data only."""
    thresholds = np.linspace(.05, .95, 181)
    values = [f1_score(targets, np.asarray(scores) >= threshold,
                       zero_division=0) for threshold in thresholds]
    index = int(np.argmax(values))
    return float(thresholds[index]), float(values[index])


def train_stage(model: nn.Module, loaders: dict[str, Any],
                config: GlassesExperimentConfig, device: torch.device,
                stage: str, epochs: int, learning_rate: float, start_epoch: int,
                history: list[dict[str, Any]], best_score: float
                ) -> tuple[float, int, float]:
    weights = training_class_weights(config.dataset_config).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=learning_rate,
                                  weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    config.checkpoint_directory.mkdir(parents=True, exist_ok=True)
    best_path = config.checkpoint_directory / f"{config.experiment_name}_best.pt"
    last_path = config.checkpoint_directory / f"{config.experiment_name}_last.pt"
    best_epoch, stale = 0, 0
    started = time.perf_counter()
    for local_epoch in range(1, epochs + 1):
        epoch = start_epoch + local_epoch
        train = run_epoch(model, loaders["train"], criterion, device, optimizer)
        validation = run_epoch(model, loaders["validation"], criterion, device, None, True)
        threshold, threshold_f1 = select_threshold(
            validation.pop("targets"), validation.pop("scores")
        )
        validation["selected_threshold"] = threshold
        validation["selected_threshold_f1"] = threshold_f1
        history.append({"epoch": epoch, "stage": stage, "train": train,
                        "validation": validation,
                        "learning_rate": optimizer.param_groups[0]["lr"]})
        if threshold_f1 > best_score:
            best_score, best_epoch, stale = threshold_f1, epoch, 0
            torch.save({"model_state": model.state_dict(), "epoch": epoch,
                        "score": best_score, "validation_threshold": threshold,
                        "validation_threshold_f1": threshold_f1,
                        "config": asdict(config)}, best_path)
        else:
            stale += 1
        torch.save({"model_state": model.state_dict(), "epoch": epoch,
                    "score": best_score, "history": history,
                    "optimizer_state": optimizer.state_dict(),
                    "scheduler_state": scheduler.state_dict(),
                    "class_weights": weights.cpu().tolist(),
                    "config": asdict(config)}, last_path)
        print(f"{config.experiment_name} epoch {epoch} [{stage}] "
              f"train_loss={train['loss']:.4f} val_loss={validation['loss']:.4f} "
              f"val_f1={validation['f1']:.4f} threshold={threshold:.3f}",
              flush=True)
        scheduler.step()
        if stale >= config.patience:
            break
    return best_score, best_epoch, time.perf_counter() - started


def save_history(config: GlassesExperimentConfig, history: list[dict[str, Any]],
                 duration: float, best_epoch: int, best_score: float) -> None:
    config.metrics_directory.mkdir(parents=True, exist_ok=True)
    (config.metrics_directory / f"{config.experiment_name}_history.json").write_text(
        json.dumps({"config": asdict(config), "duration_seconds": duration,
                    "best_epoch": best_epoch, "best_validation_f1": best_score,
                    "history": history}, indent=2, default=str), encoding="utf-8"
    )
