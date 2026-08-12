"""Small Optuna study for academically useful hyperparameter tuning."""

from __future__ import annotations

import argparse
from pathlib import Path

import optuna
import torch
import yaml
from torch.utils.data import DataLoader

from deepface_analytics.data.csv_dataset import FaceAttributesDataset
from deepface_analytics.data.transforms import build_transforms
from deepface_analytics.models import create_model
from deepface_analytics.training.losses import MultiTaskLoss
from deepface_analytics.training.trainer import run_epoch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--trials", type=int, default=20)
    args = parser.parse_args()
    settings = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    data = settings["data"]
    size = settings["project"]["image_size"]
    train_data = FaceAttributesDataset(
        data["csv_file"], data["image_directory"], data["train_split"], build_transforms(size, True)
    )
    validation_data = FaceAttributesDataset(
        data["csv_file"], data["image_directory"], data["validation_split"], build_transforms(size, False)
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def objective(trial: optuna.Trial) -> float:
        architecture = trial.suggest_categorical("architecture", ["custom_cnn", "resnet18"])
        dropout = trial.suggest_float("dropout", 0.1, 0.5)
        learning_rate = trial.suggest_float("learning_rate", 1e-5, 1e-3, log=True)
        weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True)
        batch_size = trial.suggest_categorical("batch_size", [16, 32, 64])
        model = create_model(architecture, True, 101, dropout).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=learning_rate, weight_decay=weight_decay
        )
        criterion = MultiTaskLoss()
        train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
        validation_loader = DataLoader(validation_data, batch_size=batch_size)
        for epoch in range(8):
            run_epoch(model, train_loader, criterion, device, optimizer)
            metrics = run_epoch(model, validation_loader, criterion, device)
            trial.report(metrics["total"], epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return metrics["total"]

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=args.trials)
    print("Best validation loss:", study.best_value)
    print("Best parameters:", study.best_params)


if __name__ == "__main__":
    main()
