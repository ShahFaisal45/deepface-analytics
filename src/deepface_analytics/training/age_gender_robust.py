"""Isolated Sprint 13 training, calibration, and subgroup evaluation."""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import (
    accuracy_score, f1_score, mean_absolute_error, mean_squared_error,
    r2_score, roc_auc_score,
)
from torch import nn

from deepface_analytics.data.utkface import UTKFaceConfig
from deepface_analytics.data.utkface_robust import create_robust_loaders
from deepface_analytics.models.age_gender_robust import (
    RobustAgeGenderModel, ordinal_targets,
)


@dataclass(frozen=True)
class RobustExperimentConfig:
    experiment_name: str
    task: str
    architecture: str
    age_mode: str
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
    frozen_epochs: int
    fine_tune_epochs: int
    patience: int
    balanced_age_sampling: bool
    robust_augmentation: bool

    @classmethod
    def from_yaml(cls, path: str | Path) -> "RobustExperimentConfig":
        values = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        for key in ("dataset_config", "checkpoint_directory",
                    "metrics_directory", "figures_directory"):
            values[key] = Path(values[key])
        return cls(**values)


def seed_everything(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def build_loaders(config: RobustExperimentConfig):
    dataset = UTKFaceConfig.from_yaml(config.dataset_config)
    dataset = UTKFaceConfig(
        **{**asdict(dataset), "image_size": config.image_size}
    )
    return create_robust_loaders(
        dataset, config.batch_size, config.balanced_age_sampling,
        config.robust_augmentation,
    )


def gender_weights(config: RobustExperimentConfig) -> torch.Tensor:
    dataset = UTKFaceConfig.from_yaml(config.dataset_config)
    frame = pd.read_csv(dataset.processed_directory / "samples.csv")
    counts = np.bincount(
        frame.loc[frame.split == "train", "gender"].astype(int), minlength=2
    )
    return torch.tensor(counts.sum() / (2 * counts), dtype=torch.float32)


def criterion(config: RobustExperimentConfig, device: torch.device) -> nn.Module:
    if config.task == "gender":
        return nn.CrossEntropyLoss(weight=gender_weights(config).to(device))
    if config.age_mode == "ordinal":
        return nn.BCEWithLogitsLoss()
    return nn.SmoothL1Loss(beta=5.0)


def loss_and_predictions(
    model: RobustAgeGenderModel,
    output: torch.Tensor,
    target: torch.Tensor,
    loss_function: nn.Module,
) -> tuple[torch.Tensor, torch.Tensor]:
    if model.task == "age" and model.age_mode == "ordinal":
        return loss_function(output, ordinal_targets(target)), model.decode_age(output)
    if model.task == "age":
        return loss_function(output, target), output
    return loss_function(output, target), output.argmax(1)


def run_epoch(model, loader, config, device, optimizer=None) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    loss_function = criterion(config, device)
    losses, targets, predictions = [], [], []
    with torch.set_grad_enabled(training):
        for images, target_dict, _ in loader:
            images = images.to(device)
            target = target_dict[config.task].to(device)
            output = model(images)
            loss, prediction = loss_and_predictions(
                model, output, target, loss_function
            )
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
            losses.append(float(loss.detach()))
            targets.extend(target.detach().cpu().tolist())
            predictions.extend(prediction.detach().cpu().tolist())
    result = {"loss": float(np.mean(losses))}
    if config.task == "gender":
        result.update(
            accuracy=float(accuracy_score(targets, predictions)),
            f1=float(f1_score(targets, predictions, zero_division=0)),
        )
    else:
        result["mae"] = float(mean_absolute_error(targets, predictions))
    return result


def train_stage(
    model: RobustAgeGenderModel,
    loaders,
    config: RobustExperimentConfig,
    device: torch.device,
    stage: str,
    epochs: int,
    learning_rate: float,
    epoch_offset: int,
    history: list[dict[str, Any]],
    best_score: float,
    best_epoch: int,
) -> tuple[float, int, float]:
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        parameters, lr=learning_rate, weight_decay=config.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs)
    )
    stale, started = 0, time.perf_counter()
    config.checkpoint_directory.mkdir(parents=True, exist_ok=True)
    best_path = config.checkpoint_directory / f"{config.experiment_name}_best.pt"
    last_path = config.checkpoint_directory / f"{config.experiment_name}_last.pt"
    for local_epoch in range(1, epochs + 1):
        epoch = epoch_offset + local_epoch
        train = run_epoch(model, loaders["train"], config, device, optimizer)
        validation = run_epoch(model, loaders["validation"], config, device)
        score = validation["f1"] if config.task == "gender" else -validation["mae"]
        history.append({
            "epoch": epoch, "stage": stage, "train": train,
            "validation": validation,
            "learning_rate": optimizer.param_groups[0]["lr"],
        })
        if score > best_score:
            best_score, best_epoch, stale = score, epoch, 0
            torch.save({
                "model_state": model.state_dict(), "epoch": epoch,
                "validation_score": score, "config": asdict(config),
            }, best_path)
        else:
            stale += 1
        torch.save({
            "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(), "epoch": epoch,
            "best_score": best_score, "best_epoch": best_epoch,
            "history": history, "config": asdict(config),
        }, last_path)
        print(
            f"{config.experiment_name} epoch={epoch} stage={stage} "
            f"train={train} validation={validation}", flush=True
        )
        scheduler.step()
        if stale >= config.patience:
            break
    return best_score, best_epoch, time.perf_counter() - started


def collect(model, loader, config, device):
    model.eval()
    targets, outputs, indices = [], [], []
    with torch.inference_mode():
        for images, target_dict, batch_indices in loader:
            raw = model(images.to(device)).cpu()
            if config.task == "age":
                raw = model.decode_age(raw)
            outputs.append(raw)
            targets.append(target_dict[config.task])
            indices.extend(batch_indices.tolist())
    return torch.cat(targets), torch.cat(outputs), indices


def fit_temperature(logits: torch.Tensor, targets: torch.Tensor) -> float:
    log_temperature = torch.zeros(1, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_temperature], lr=.05, max_iter=80)
    loss_function = nn.CrossEntropyLoss()

    def closure():
        optimizer.zero_grad()
        loss = loss_function(logits / log_temperature.exp(), targets.long())
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(log_temperature.exp().detach().clamp(.25, 8.0))


def select_uncertainty_threshold(
    probabilities: torch.Tensor, targets: torch.Tensor, target_accuracy: float = .90
) -> float:
    confidence, prediction = probabilities.max(1)
    candidates = np.arange(.50, .951, .01)
    feasible: list[tuple[float, float]] = []
    for threshold in candidates:
        selected = confidence >= threshold
        if int(selected.sum()) < 50:
            continue
        accuracy = float((prediction[selected] == targets[selected]).float().mean())
        if accuracy >= target_accuracy:
            feasible.append((float(selected.float().mean()), float(threshold)))
    return max(feasible)[1] if feasible else .60


def classification_metrics(targets, logits, temperature=1.0):
    probabilities = (logits / temperature).softmax(1)[:, 1].numpy()
    predictions = (probabilities >= .5).astype(int)
    y = targets.numpy()
    return {
        "accuracy": float(accuracy_score(y, predictions)),
        "f1": float(f1_score(y, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, probabilities)),
    }


def regression_metrics(targets, predictions):
    y, p = targets.numpy(), predictions.numpy()
    return {
        "mae": float(mean_absolute_error(y, p)),
        "rmse": float(mean_squared_error(y, p) ** .5),
        "r2": float(r2_score(y, p)),
    }


def subgroup_metrics(
    targets: torch.Tensor,
    outputs: torch.Tensor,
    frame: pd.DataFrame,
    config: RobustExperimentConfig,
    temperature: float = 1.0,
) -> dict[str, Any]:
    results: dict[str, Any] = {}
    groups = {
        "children_0_12": frame["age"] <= 12,
        "teenagers_13_19": frame["age"].between(13, 19),
        "adults_20_plus": frame["age"] >= 20,
    }
    for name, mask in groups.items():
        selected = torch.tensor(mask.to_numpy(), dtype=torch.bool)
        metric = (
            classification_metrics(targets[selected], outputs[selected], temperature)
            if config.task == "gender"
            else regression_metrics(targets[selected], outputs[selected])
        )
        results[name] = {"samples": int(selected.sum()), **metric}
    return results

