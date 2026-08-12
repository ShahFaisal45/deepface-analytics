"""Create task comparisons and gender Grad-CAM from completed experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from deepface_analytics.evaluation.age_gender import generate_gender_gradcam
from deepface_analytics.models.age_gender import create_age_gender_model
from deepface_analytics.training.age_gender import (
    AgeGenderExperimentConfig,
    build_experiment_loaders,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", nargs="+", type=Path, required=True)
    args = parser.parse_args()
    results, configs = [], {}
    for path in args.configs:
        config = AgeGenderExperimentConfig.from_yaml(path)
        configs[config.experiment_name] = config
        result_path = config.metrics_directory / f"{config.experiment_name}_result.json"
        if result_path.exists():
            results.append(json.loads(result_path.read_text(encoding="utf-8")))
    frame = pd.DataFrame(
        {
            "experiment": result["experiment"],
            "task": result["task"],
            "architecture": result["architecture"],
            "best_validation_metric": result["best_validation_metric"],
            **{f"test_{key}": value for key, value in result["test_metrics"].items()},
            "training_seconds": result["training_duration_seconds"],
        }
        for result in results
    )
    output = Path("reports/metrics/age_gender")
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / "model_comparison.csv", index=False)
    lines = ["# UTKFace Age and Gender Model Comparison", ""]
    for task in ("gender", "age"):
        subset = frame.loc[frame["task"] == task]
        columns = list(subset.columns)
        rows = [
            "| " + " | ".join(columns) + " |",
            "| " + " | ".join("---" for _ in columns) + " |",
        ]
        rows.extend(
            "| "
            + " | ".join(
                f"{value:.4f}" if isinstance(value, float) else str(value)
                for value in row
            )
            + " |"
            for row in subset.itertuples(index=False, name=None)
        )
        lines.extend([f"## {task.title()}", "", *rows, ""])
    report = Path("reports/age_gender_model_comparison.md")
    report.write_text("\n".join(lines), encoding="utf-8")

    gender = frame.loc[frame["task"] == "gender"].sort_values(
        "best_validation_metric", ascending=False
    )
    best_name = str(gender.iloc[0]["experiment"])
    config = configs[best_name]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_age_gender_model(
        config.architecture, "gender", config.dropout, pretrained=False
    ).to(device)
    checkpoint = torch.load(
        config.checkpoint_directory / f"{best_name}_best.pt",
        map_location=device,
        weights_only=False,
    )
    model.load_state_dict(checkpoint["model_state"])
    generate_gender_gradcam(
        model, build_experiment_loaders(config)["test"], config, device
    )
    print(frame.to_string(index=False))


if __name__ == "__main__":
    main()
