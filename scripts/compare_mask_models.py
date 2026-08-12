"""Create face-mask model comparison artifacts from completed evaluations."""

import json
from pathlib import Path

import pandas as pd


def main() -> None:
    metrics_dir = Path("reports/metrics/mask")
    rows = []
    for path in sorted(metrics_dir.glob("*_test_metrics.json")):
        values = json.loads(path.read_text(encoding="utf-8"))
        rows.append({key: values[key] for key in (
            "experiment_name", "architecture", "best_validation_f1",
            "best_validation_epoch", "training_duration_seconds", "accuracy",
            "precision", "recall", "f1", "balanced_accuracy", "roc_auc"
        )})
    if not rows:
        raise FileNotFoundError("No completed mask test evaluations found")
    frame = pd.DataFrame(rows).sort_values("best_validation_f1", ascending=False)
    csv_path = metrics_dir / "model_comparison.csv"
    frame.to_csv(csv_path, index=False)
    columns = list(frame.columns)
    markdown = [
        "| " + " | ".join(columns) + " |",
        "|" + "|".join("---" for _ in columns) + "|",
    ]
    for _, row in frame.iterrows():
        markdown.append("| " + " | ".join(
            f"{value:.4f}" if isinstance(value, float) else str(value)
            for value in row
        ) + " |")
    report = """# Face Mask Model Comparison

Models were selected only by validation F1. Each selected checkpoint was then
evaluated once on the untouched test split.

""" + "\n".join(markdown) + """

The transfer-learning experiment used official ImageNet-pretrained ResNet-18
weights, trained its classification head first, then fine-tuned `layer4` at a
lower learning rate. See the experiment history JSON files for every epoch.
"""
    Path("reports/mask_model_comparison.md").write_text(report, encoding="utf-8")
    print(frame.to_string(index=False))


if __name__ == "__main__":
    main()
