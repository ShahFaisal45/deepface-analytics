"""Training loop for UTKFace age regression and gender classification."""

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
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error
from torch import nn

from deepface_analytics.data.utkface import (
    UTKFaceConfig,
    create_utkface_loaders,
)


@dataclass(frozen=True)
class AgeGenderExperimentConfig:
    experiment_name: str
    task: str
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

    @classmethod
    def from_yaml(cls, path: str | Path) -> "AgeGenderExperimentConfig":
        values = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        for key in (
            "dataset_config",
            "checkpoint_directory",
            "metrics_directory",
            "figures_directory",
        ):
            values[key] = Path(values[key])
        return cls(**values)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def build_experiment_loaders(config: AgeGenderExperimentConfig) -> dict[str, Any]:
    dataset_config = UTKFaceConfig.from_yaml(config.dataset_config)
    dataset_config = replace(
        dataset_config,
        image_size=config.image_size,
        dataloader={**dataset_config.dataloader, "batch_size": config.batch_size},
    )
    return create_utkface_loaders(dataset_config)


def gender_class_weights(dataset_config_path: Path) -> torch.Tensor:
    dataset_config = UTKFaceConfig.from_yaml(dataset_config_path)
    import pandas as pd

    frame = pd.read_csv(dataset_config.processed_directory / "samples.csv")
    counts = np.bincount(
        frame.loc[frame["split"] == "train", "gender"].to_numpy(), minlength=2
    )
    return torch.tensor(counts.sum() / (2 * counts), dtype=torch.float32)


def _criterion(config: AgeGenderExperimentConfig, device: torch.device) -> nn.Module:
    if config.task == "gender":
        return nn.CrossEntropyLoss(
            weight=gender_class_weights(config.dataset_config).to(device)
        )
    return nn.SmoothL1Loss(beta=5.0)


def _optimizer(config: AgeGenderExperimentConfig, model: nn.Module, lr: float) -> Any:
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if config.optimizer == "sgd":
        return torch.optim.SGD(
            parameters, lr=lr, momentum=0.9, weight_decay=config.weight_decay
        )
    return torch.optim.AdamW(parameters, lr=lr, weight_decay=config.weight_decay)


def run_epoch(
    model: nn.Module,
    loader: Any,
    criterion: nn.Module,
    task: str,
    device: torch.device,
    optimizer: Any | None,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    losses, targets, predictions = [], [], []
    with torch.set_grad_enabled(training):
        for images, target_dict, _indices in loader:
            images = images.to(device)
            target = target_dict[task].to(device)
            output = model(images)
            loss = criterion(output, target)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
            losses.append(float(loss.detach()))
            targets.extend(target.cpu().tolist())
            predictions.extend(
                output.argmax(1).detach().cpu().tolist()
                if task == "gender"
                else output.detach().cpu().tolist()
            )
    metrics = {"loss": float(np.mean(losses))}
    if task == "gender":
        metrics.update(
            {
                "accuracy": float(accuracy_score(targets, predictions)),
                "f1": float(f1_score(targets, predictions, zero_division=0)),
            }
        )
    else:
        metrics["mae"] = float(mean_absolute_error(targets, predictions))
    return metrics


def train_stage(
    model: nn.Module,
    loaders: dict[str, Any],
    config: AgeGenderExperimentConfig,
    device: torch.device,
    stage: str,
    epochs: int,
    learning_rate: float,
    start_epoch: int,
    history: list[dict[str, Any]],
    best_score: float,
) -> tuple[list[dict[str, Any]], float, int, float]:
    criterion = _criterion(config, device)
    optimizer = _optimizer(config, model, learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs)
    )
    config.checkpoint_directory.mkdir(parents=True, exist_ok=True)
    best_path = config.checkpoint_directory / f"{config.experiment_name}_best.pt"
    last_path = config.checkpoint_directory / f"{config.experiment_name}_last.pt"
    best_epoch = 0
    stale = 0
    started = time.perf_counter()
    for local_epoch in range(1, epochs + 1):
        epoch = start_epoch + local_epoch
        train_metrics = run_epoch(
            model, loaders["train"], criterion, config.task, device, optimizer
        )
        validation_metrics = run_epoch(
            model, loaders["validation"], criterion, config.task, device, None
        )
        score = (
            validation_metrics["f1"]
            if config.task == "gender"
            else -validation_metrics["mae"]
        )
        record = {
            "epoch": epoch,
            "stage": stage,
            "train": train_metrics,
            "validation": validation_metrics,
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        history.append(record)
        if score > best_score:
            best_score, best_epoch, stale = score, epoch, 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "epoch": epoch,
                    "score": score,
                    "config": asdict(config),
                },
                best_path,
            )
        else:
            stale += 1
        torch.save(
            {
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "epoch": epoch,
                "score": best_score,
                "history": history,
                "config": asdict(config),
            },
            last_path,
        )
        metric_text = (
            f"f1={validation_metrics['f1']:.4f}"
            if config.task == "gender"
            else f"mae={validation_metrics['mae']:.3f}"
        )
        print(
            f"{config.experiment_name} epoch {epoch} [{stage}] "
            f"train_loss={train_metrics['loss']:.4f} "
            f"val_loss={validation_metrics['loss']:.4f} {metric_text}",
            flush=True,
        )
        scheduler.step()
        if stale >= config.patience:
            break
    return history, best_score, best_epoch, time.perf_counter() - started


def save_history(
    config: AgeGenderExperimentConfig,
    history: list[dict[str, Any]],
    duration: float,
    best_epoch: int,
    best_score: float,
) -> None:
    config.metrics_directory.mkdir(parents=True, exist_ok=True)
    (
        config.metrics_directory / f"{config.experiment_name}_history.json"
    ).write_text(
        json.dumps(
            {
                "config": asdict(config),
                "duration_seconds": duration,
                "best_epoch": best_epoch,
                "best_validation_score": best_score,
                "history": history,
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
