from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, mean_absolute_error


def classification_metrics(targets: list[int], predictions: list[int]) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(targets, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(targets, predictions)),
        "macro_f1": float(f1_score(targets, predictions, average="macro", zero_division=0)),
    }


def age_metrics(targets: list[float], predictions: list[float]) -> dict[str, float]:
    target_array = np.asarray(targets)
    prediction_array = np.asarray(predictions)
    errors = np.abs(target_array - prediction_array)
    return {
        "mae": float(mean_absolute_error(target_array, prediction_array)),
        "within_5_years": float(np.mean(errors <= 5)),
        "within_10_years": float(np.mean(errors <= 10)),
    }

