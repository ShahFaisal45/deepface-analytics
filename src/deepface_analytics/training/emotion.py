"""Training utilities for FER2013 emotion-only experiments."""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2


@dataclass(frozen=True)
class EmotionExperimentConfig:
    experiment_name: str
    architecture: str
    processed_directory: Path
    checkpoint_directory: Path
    metrics_directory: Path
    figures_directory: Path
    seed: int
    image_size: int
    channels: int
    augmentation: bool
    batch_size: int
    num_workers: int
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
    def from_yaml(cls, path: str | Path) -> "EmotionExperimentConfig":
        values = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        for key in (
            "processed_directory",
            "checkpoint_directory",
            "metrics_directory",
            "figures_directory",
        ):
            values[key] = Path(values[key])
        return cls(**values)


class EmotionArrayDataset(Dataset[tuple[torch.Tensor, torch.Tensor, int]]):
    def __init__(
        self, root: Path, split: str, image_size: int, channels: int, augment: bool
    ) -> None:
        if augment and split != "train":
            raise ValueError("Augmentation is restricted to the training split")
        self.images = np.load(root / "images.npy", mmap_mode="r")
        self.labels = np.load(root / "labels.npy", mmap_mode="r")
        splits = np.load(root / "splits.npy")
        self.indices = np.flatnonzero(splits == split)
        operations: list[Any] = []
        if augment:
            operations.extend(
                [
                    v2.RandomHorizontalFlip(0.5),
                    v2.RandomAffine(10, translate=(0.08, 0.08), scale=(0.9, 1.1)),
                    v2.RandomErasing(p=0.1, scale=(0.02, 0.1)),
                ]
            )
        if image_size != 48:
            operations.append(v2.Resize((image_size, image_size), antialias=True))
        operations.append(v2.ToDtype(torch.float32, scale=True))
        if channels == 3:
            operations.append(v2.Lambda(lambda tensor: tensor.repeat(3, 1, 1)))
            operations.append(
                v2.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            )
        else:
            operations.append(v2.Normalize([0.507743], [0.255009]))
        self.transform = v2.Compose(operations)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        source_index = int(self.indices[index])
        image = torch.from_numpy(np.array(self.images[source_index], copy=True)).unsqueeze(0)
        label = torch.tensor(int(self.labels[source_index]), dtype=torch.long)
        return self.transform(image), label, source_index


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def build_loaders(
    config: EmotionExperimentConfig,
) -> dict[str, DataLoader[tuple[torch.Tensor, torch.Tensor, int]]]:
    generator = torch.Generator().manual_seed(config.seed)
    return {
        split: DataLoader(
            EmotionArrayDataset(
                config.processed_directory,
                split,
                config.image_size,
                config.channels,
                augment=config.augmentation and split == "train",
            ),
            batch_size=config.batch_size,
            shuffle=split == "train",
            num_workers=config.num_workers,
            generator=generator if split == "train" else None,
        )
        for split in ("train", "validation", "test")
    }


def class_weights(processed_directory: Path) -> torch.Tensor:
    labels = np.load(processed_directory / "labels.npy", mmap_mode="r")
    splits = np.load(processed_directory / "splits.npy")
    counts = np.bincount(labels[splits == "train"], minlength=7)
    weights = counts.sum() / (len(counts) * counts)
    return torch.tensor(weights, dtype=torch.float32)


def build_weighted_loss(processed_directory: Path, device: torch.device) -> nn.Module:
    return nn.CrossEntropyLoss(weight=class_weights(processed_directory).to(device))


def _optimizer(
    name: str, parameters: Any, learning_rate: float, weight_decay: float
) -> torch.optim.Optimizer:
    trainable = [parameter for parameter in parameters if parameter.requires_grad]
    if name.lower() == "sgd":
        return torch.optim.SGD(
            trainable, lr=learning_rate, momentum=0.9, weight_decay=weight_decay
        )
    return torch.optim.AdamW(trainable, lr=learning_rate, weight_decay=weight_decay)


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    losses: list[float] = []
    targets: list[int] = []
    predictions: list[int] = []
    with torch.set_grad_enabled(training):
        for images, labels, _indices in loader:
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
        "macro_f1": float(f1_score(targets, predictions, average="macro", zero_division=0)),
    }


def train_stage(
    model: nn.Module,
    loaders: dict[str, DataLoader],
    config: EmotionExperimentConfig,
    device: torch.device,
    stage: str,
    epochs: int,
    learning_rate: float,
    start_epoch: int,
    history: list[dict[str, Any]],
    best_macro_f1: float,
    resume_state: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], float, int, float]:
    criterion = build_weighted_loss(config.processed_directory, device)
    optimizer = _optimizer(
        config.optimizer, model.parameters(), learning_rate, config.weight_decay
    )
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
        if config.scheduler == "cosine"
        else torch.optim.lr_scheduler.StepLR(optimizer, step_size=2, gamma=0.5)
    )
    if resume_state is not None and resume_state.get("stage") == stage:
        optimizer.load_state_dict(resume_state["optimizer_state"])
        scheduler.load_state_dict(resume_state["scheduler_state"])
    checkpoint_path = config.checkpoint_directory / f"{config.experiment_name}_best.pt"
    last_path = config.checkpoint_directory / f"{config.experiment_name}_last.pt"
    config.checkpoint_directory.mkdir(parents=True, exist_ok=True)
    stale = 0
    best_epoch = max(
        (
            int(record["epoch"])
            for record in history
            if record["validation"]["macro_f1"] == best_macro_f1
        ),
        default=0,
    )
    started = time.perf_counter()
    for local_epoch in range(1, epochs + 1):
        epoch = start_epoch + local_epoch
        train_metrics = _run_epoch(model, loaders["train"], criterion, device, optimizer)
        validation_metrics = _run_epoch(
            model, loaders["validation"], criterion, device, None
        )
        current_lr = optimizer.param_groups[0]["lr"]
        record = {
            "epoch": epoch,
            "stage": stage,
            "train": train_metrics,
            "validation": validation_metrics,
            "learning_rate": current_lr,
        }
        history.append(record)
        improved = validation_metrics["macro_f1"] > best_macro_f1
        if improved:
            best_macro_f1 = validation_metrics["macro_f1"]
            best_epoch = epoch
            stale = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "epoch": epoch,
                    "stage": stage,
                    "best_validation_macro_f1": best_macro_f1,
                    "config": asdict(config),
                },
                checkpoint_path,
            )
        else:
            stale += 1
        torch.save(
            {
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "epoch": epoch,
                "stage": stage,
                "best_validation_macro_f1": best_macro_f1,
                "history": history,
                "config": asdict(config),
            },
            last_path,
        )
        print(
            f"{config.experiment_name} epoch {epoch} [{stage}] "
            f"train loss={train_metrics['loss']:.4f} f1={train_metrics['macro_f1']:.4f} "
            f"val loss={validation_metrics['loss']:.4f} "
            f"f1={validation_metrics['macro_f1']:.4f} lr={current_lr:.2e}",
            flush=True,
        )
        scheduler.step()
        if stale >= config.patience:
            print(f"Early stopping stage {stage}", flush=True)
            break
    duration = time.perf_counter() - started
    return history, best_macro_f1, best_epoch, duration


def save_history(
    config: EmotionExperimentConfig,
    history: list[dict[str, Any]],
    duration_seconds: float,
    best_epoch: int,
    best_macro_f1: float,
) -> Path:
    config.metrics_directory.mkdir(parents=True, exist_ok=True)
    path = config.metrics_directory / f"{config.experiment_name}_history.json"
    path.write_text(
        json.dumps(
            {
                "experiment": config.experiment_name,
                "config": asdict(config),
                "duration_seconds": duration_seconds,
                "best_epoch": best_epoch,
                "best_validation_macro_f1": best_macro_f1,
                "history": history,
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    return path
