"""Train a custom or transfer-learning multi-task model."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from deepface_analytics.data.csv_dataset import FaceAttributesDataset
from deepface_analytics.data.transforms import build_transforms
from deepface_analytics.models import create_model
from deepface_analytics.training.trainer import fit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--architecture", default=None)
    args = parser.parse_args()
    settings = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    seed = settings["project"]["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    image_size = settings["project"]["image_size"]
    data_settings = settings["data"]
    training = settings["training"]
    architecture = args.architecture or settings["model"]["architecture"]
    train_dataset = FaceAttributesDataset(
        data_settings["csv_file"],
        data_settings["image_directory"],
        data_settings["train_split"],
        build_transforms(image_size, training=True),
    )
    validation_dataset = FaceAttributesDataset(
        data_settings["csv_file"],
        data_settings["image_directory"],
        data_settings["validation_split"],
        build_transforms(image_size, training=False),
    )
    loader_arguments = {
        "batch_size": training["batch_size"],
        "num_workers": training["num_workers"],
        "pin_memory": torch.cuda.is_available(),
    }
    train_loader = DataLoader(train_dataset, shuffle=True, **loader_arguments)
    validation_loader = DataLoader(validation_dataset, shuffle=False, **loader_arguments)
    model = create_model(
        architecture,
        settings["model"]["pretrained"],
        settings["model"]["age_bins"],
        settings["model"]["dropout"],
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    output_directory = Path(training["output_directory"])
    checkpoint = output_directory / f"{architecture}_best.pt"
    history = fit(
        model,
        train_loader,
        validation_loader,
        device,
        training["epochs"],
        training["learning_rate"],
        training["weight_decay"],
        training["patience"],
        checkpoint,
    )
    output_directory.mkdir(parents=True, exist_ok=True)
    (output_directory / f"{architecture}_history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()

