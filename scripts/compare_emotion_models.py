"""Compare completed emotion experiments and generate Grad-CAM for the best."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from deepface_analytics.evaluation.emotion import generate_gradcam_figure
from deepface_analytics.models.emotion import create_emotion_model
from deepface_analytics.training.emotion import (
    EmotionExperimentConfig,
    build_loaders,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--configs", type=Path, nargs="+", required=True
    )
    parser.add_argument(
        "--output", type=Path, default=Path("reports/emotion_model_comparison.md")
    )
    args = parser.parse_args()
    rows = []
    configs: dict[str, EmotionExperimentConfig] = {}
    for path in args.configs:
        config = EmotionExperimentConfig.from_yaml(path)
        configs[config.experiment_name] = config
        result_path = config.metrics_directory / f"{config.experiment_name}_result.json"
        if not result_path.exists():
            continue
        result = json.loads(result_path.read_text(encoding="utf-8"))
        rows.append(
            {
                "experiment": result["experiment"],
                "architecture": result["architecture"],
                "augmentation": config.augmentation,
                "best_validation_epoch": result["best_validation_epoch"],
                "best_validation_macro_f1": result["best_validation_macro_f1"],
                "test_accuracy": result["test_metrics"]["accuracy"],
                "test_balanced_accuracy": result["test_metrics"]["balanced_accuracy"],
                "test_macro_f1": result["test_metrics"]["macro_f1"],
                "test_weighted_f1": result["test_metrics"]["weighted_f1"],
                "training_seconds": result["training_duration_seconds"],
            }
        )
    if not rows:
        raise RuntimeError("No completed experiment results found")
    frame = pd.DataFrame(rows).sort_values("best_validation_macro_f1", ascending=False)
    metrics_directory = Path("reports/metrics/emotion")
    metrics_directory.mkdir(parents=True, exist_ok=True)
    frame.to_csv(metrics_directory / "model_comparison.csv", index=False)
    best_name = str(frame.iloc[0]["experiment"])
    best_config = configs[best_name]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_emotion_model(
        best_config.architecture, best_config.dropout, pretrained=False
    ).to(device)
    checkpoint = torch.load(
        best_config.checkpoint_directory / f"{best_name}_best.pt",
        map_location=device,
        weights_only=False,
    )
    model.load_state_dict(checkpoint["model_state"])
    gradcam_path = generate_gradcam_figure(
        model, build_loaders(best_config)["test"], device, best_config
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    columns = list(frame.columns)
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join("---" for _ in columns) + " |"
    body = "\n".join(
        "| "
        + " | ".join(
            f"{value:.4f}" if isinstance(value, float) else str(value)
            for value in row
        )
        + " |"
        for row in frame.itertuples(index=False, name=None)
    )
    args.output.write_text(
        "# FER2013 Emotion Model Comparison\n\n"
        + "\n".join((header, separator, body))
        + f"\n\nBest model selected by validation macro F1: **{best_name}**.\n\n"
        + f"Grad-CAM: `{gradcam_path}`\n",
        encoding="utf-8",
    )
    print(frame.to_string(index=False))


if __name__ == "__main__":
    main()
