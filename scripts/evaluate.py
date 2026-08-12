"""Evaluate a trained model on the test split and save readable metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from deepface_analytics.data.csv_dataset import FaceAttributesDataset, TASKS
from deepface_analytics.data.transforms import build_transforms
from deepface_analytics.evaluation.metrics import age_metrics, classification_metrics
from deepface_analytics.models import create_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--architecture", default="resnet18")
    parser.add_argument("--output", type=Path, default=Path("reports/test_metrics.json"))
    args = parser.parse_args()
    settings = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    data = settings["data"]
    dataset = FaceAttributesDataset(
        data["csv_file"],
        data["image_directory"],
        data["test_split"],
        build_transforms(settings["project"]["image_size"], False),
    )
    loader = DataLoader(dataset, batch_size=settings["training"]["batch_size"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_model(
        args.architecture,
        pretrained=False,
        age_bins=settings["model"]["age_bins"],
        dropout=settings["model"]["dropout"],
    ).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=True))
    model.eval()

    targets = {task: [] for task in TASKS}
    predictions = {task: [] for task in TASKS}
    with torch.inference_mode():
        for batch in loader:
            outputs = model(batch["image"].to(device))
            for task in TASKS:
                valid = batch["valid"][task].bool()
                if not valid.any():
                    continue
                targets[task].extend(batch["labels"][task][valid].tolist())
                if task == "age":
                    probabilities = outputs[task][valid.to(device)].softmax(dim=1)
                    ages = torch.arange(probabilities.shape[1], device=device)
                    predictions[task].extend((probabilities @ ages.float()).cpu().tolist())
                else:
                    predictions[task].extend(
                        outputs[task][valid.to(device)].argmax(dim=1).cpu().tolist()
                    )

    results: dict[str, dict[str, float]] = {}
    for task in TASKS:
        if targets[task]:
            results[task] = (
                age_metrics(targets[task], predictions[task])
                if task == "age"
                else classification_metrics(targets[task], predictions[task])
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

