"""Create comparison CSV and Markdown for completed glasses experiments."""

import json
from pathlib import Path

import pandas as pd


def main() -> None:
    directory = Path("reports/metrics/glasses")
    rows = []
    for path in sorted(directory.glob("*_test_metrics.json")):
        values = json.loads(path.read_text(encoding="utf-8"))
        test = values["selected_threshold_metrics"]
        rows.append({
            "experiment": values["experiment_name"],
            "architecture": values["architecture"],
            "best_validation_epoch": values["best_validation_epoch"],
            "best_validation_f1": values["best_validation_f1_default_threshold"],
            "threshold": values["validation_selected_threshold"],
            "duration_seconds": values["training_duration_seconds"],
            **{key: test[key] for key in (
                "accuracy", "balanced_accuracy", "precision", "recall", "f1",
                "macro_f1", "weighted_f1", "roc_auc", "pr_auc", "specificity")},
        })
    frame = pd.DataFrame(rows).sort_values("best_validation_f1", ascending=False)
    directory.mkdir(parents=True, exist_ok=True)
    frame.to_csv(directory / "model_comparison.csv", index=False)
    columns = list(frame.columns)
    lines = ["| " + " | ".join(columns) + " |",
             "|" + "|".join("---" for _ in columns) + "|"]
    for _, row in frame.iterrows():
        lines.append("| " + " | ".join(
            f"{item:.4f}" if isinstance(item, float) else str(item) for item in row
        ) + " |")
    Path("reports/glasses_model_comparison.md").write_text(
        "# Eyeglasses Model Comparison\n\n"
        "Both models used the documented seed-42 subset, were selected by "
        "validation positive-class F1 at the default threshold, and were "
        "evaluated once on the complete untouched official test partition. "
        "Reported operating thresholds were selected on validation only.\n\n"
        + "\n".join(lines), encoding="utf-8")
    print(frame.to_string(index=False))


if __name__ == "__main__":
    main()

