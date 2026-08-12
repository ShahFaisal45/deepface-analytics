"""FER2013 emotion evaluation, plots, examples, and Grad-CAM."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)
from torch import nn

from deepface_analytics.data.fer2013 import CLASS_NAMES
from deepface_analytics.training.emotion import EmotionExperimentConfig


def evaluate_test_set(
    model: nn.Module,
    loader: Any,
    device: torch.device,
    config: EmotionExperimentConfig,
) -> dict[str, Any]:
    model.eval()
    targets: list[int] = []
    predictions: list[int] = []
    confidences: list[float] = []
    source_indices: list[int] = []
    with torch.inference_mode():
        for images, labels, indices in loader:
            probabilities = model(images.to(device)).softmax(1).cpu()
            targets.extend(labels.tolist())
            predictions.extend(probabilities.argmax(1).tolist())
            confidences.extend(probabilities.max(1).values.tolist())
            source_indices.extend(indices.tolist())

    precision, recall, class_f1, support = precision_recall_fscore_support(
        targets, predictions, labels=range(7), zero_division=0
    )
    matrix = confusion_matrix(targets, predictions, labels=range(7))
    normalized = confusion_matrix(
        targets, predictions, labels=range(7), normalize="true"
    )
    metrics = {
        "accuracy": float(accuracy_score(targets, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(targets, predictions)),
        "macro_precision": float(
            precision_score(targets, predictions, average="macro", zero_division=0)
        ),
        "macro_recall": float(
            recall_score(targets, predictions, average="macro", zero_division=0)
        ),
        "macro_f1": float(f1_score(targets, predictions, average="macro", zero_division=0)),
        "weighted_f1": float(
            f1_score(targets, predictions, average="weighted", zero_division=0)
        ),
        "per_class": {
            name: {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(class_f1[index]),
                "support": int(support[index]),
            }
            for index, name in enumerate(CLASS_NAMES)
        },
        "confusion_matrix": matrix.tolist(),
        "normalized_confusion_matrix": normalized.tolist(),
        "classification_report": classification_report(
            targets,
            predictions,
            target_names=CLASS_NAMES,
            output_dict=True,
            zero_division=0,
        ),
    }
    config.metrics_directory.mkdir(parents=True, exist_ok=True)
    path = config.metrics_directory / f"{config.experiment_name}_test_metrics.json"
    path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (
        config.metrics_directory
        / f"{config.experiment_name}_classification_report.txt"
    ).write_text(
        classification_report(
            targets,
            predictions,
            target_names=CLASS_NAMES,
            zero_division=0,
        ),
        encoding="utf-8",
    )
    pd.DataFrame(
        {
            "source_index": source_indices,
            "true_label": targets,
            "predicted_label": predictions,
            "confidence": confidences,
            "correct": np.asarray(targets) == np.asarray(predictions),
        }
    ).to_csv(
        config.metrics_directory / f"{config.experiment_name}_test_predictions.csv",
        index=False,
    )
    _evaluation_figures(
        config, matrix, normalized, class_f1, targets, predictions, confidences, source_indices
    )
    return metrics


def plot_training_history(config: EmotionExperimentConfig, history: list[dict[str, Any]]) -> None:
    config.figures_directory.mkdir(parents=True, exist_ok=True)
    epochs = [record["epoch"] for record in history]
    for metric, label in (
        ("loss", "Loss"),
        ("accuracy", "Accuracy"),
        ("macro_f1", "Macro F1"),
    ):
        figure, axis = plt.subplots(figsize=(7, 4))
        axis.plot(epochs, [r["train"][metric] for r in history], marker="o", label="train")
        axis.plot(
            epochs,
            [r["validation"][metric] for r in history],
            marker="o",
            label="validation",
        )
        axis.set_xlabel("Epoch")
        axis.set_ylabel(label)
        axis.set_title(f"{config.experiment_name}: {label}")
        axis.legend()
        figure.tight_layout()
        figure.savefig(
            config.figures_directory / f"{config.experiment_name}_{metric}.png", dpi=180
        )
        plt.close(figure)


def _evaluation_figures(
    config: EmotionExperimentConfig,
    matrix: np.ndarray,
    normalized: np.ndarray,
    class_f1: np.ndarray,
    targets: list[int],
    predictions: list[int],
    confidences: list[float],
    source_indices: list[int],
) -> None:
    config.figures_directory.mkdir(parents=True, exist_ok=True)
    for values, suffix, formatting in (
        (matrix, "confusion_matrix", "d"),
        (normalized, "confusion_matrix_normalized", ".2f"),
    ):
        figure, axis = plt.subplots(figsize=(8, 7))
        sns.heatmap(
            values,
            annot=True,
            fmt=formatting,
            cmap="Blues",
            xticklabels=CLASS_NAMES,
            yticklabels=CLASS_NAMES,
            ax=axis,
        )
        axis.set_xlabel("Predicted")
        axis.set_ylabel("True")
        figure.tight_layout()
        figure.savefig(
            config.figures_directory / f"{config.experiment_name}_{suffix}.png", dpi=180
        )
        plt.close(figure)
    figure, axis = plt.subplots(figsize=(8, 4))
    axis.bar(CLASS_NAMES, class_f1)
    axis.set_ylim(0, 1)
    axis.set_ylabel("F1")
    axis.tick_params(axis="x", rotation=30)
    figure.tight_layout()
    figure.savefig(
        config.figures_directory / f"{config.experiment_name}_per_class_f1.png", dpi=180
    )
    plt.close(figure)
    raw_images = np.load(config.processed_directory / "images.npy", mmap_mode="r")
    correct = [i for i, (a, b) in enumerate(zip(targets, predictions, strict=True)) if a == b]
    incorrect = [i for i, (a, b) in enumerate(zip(targets, predictions, strict=True)) if a != b]
    _sample_grid(
        raw_images,
        correct[:16],
        targets,
        predictions,
        confidences,
        source_indices,
        config.figures_directory / f"{config.experiment_name}_correct_samples.png",
    )
    _sample_grid(
        raw_images,
        sorted(incorrect, key=lambda i: confidences[i], reverse=True)[:16],
        targets,
        predictions,
        confidences,
        source_indices,
        config.figures_directory / f"{config.experiment_name}_incorrect_samples.png",
    )


def _sample_grid(
    images: np.ndarray,
    positions: list[int],
    targets: list[int],
    predictions: list[int],
    confidences: list[float],
    source_indices: list[int],
    path: Path,
) -> None:
    figure, axes = plt.subplots(4, 4, figsize=(9, 9))
    for axis, position in zip(axes.flat, positions, strict=False):
        axis.imshow(images[source_indices[position]], cmap="gray", vmin=0, vmax=255)
        axis.set_title(
            f"T: {CLASS_NAMES[targets[position]]}\n"
            f"P: {CLASS_NAMES[predictions[position]]} ({confidences[position]:.2f})",
            fontsize=8,
        )
        axis.axis("off")
    for axis in axes.flat[len(positions) :]:
        axis.axis("off")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


class EmotionGradCAM:
    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        layer = model.gradcam_layer
        self.forward_hook = layer.register_forward_hook(self._forward)
        self.backward_hook = layer.register_full_backward_hook(self._backward)

    def _forward(self, _module: nn.Module, _inputs: Any, output: torch.Tensor) -> None:
        self.activations = output

    def _backward(self, _module: nn.Module, _inputs: Any, output: Any) -> None:
        self.gradients = output[0]

    def generate(self, image: torch.Tensor, class_index: int) -> np.ndarray:
        self.model.zero_grad(set_to_none=True)
        logits = self.model(image)
        logits[:, class_index].sum().backward()
        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM feature hooks failed")
        weights = self.gradients.mean((2, 3), keepdim=True)
        heatmap = torch.relu((weights * self.activations).sum(1, keepdim=True))
        heatmap = nn.functional.interpolate(
            heatmap, image.shape[-2:], mode="bilinear", align_corners=False
        )[0, 0]
        heatmap -= heatmap.min()
        heatmap /= heatmap.max() + 1e-8
        return heatmap.detach().cpu().numpy()

    def close(self) -> None:
        self.forward_hook.remove()
        self.backward_hook.remove()


def generate_gradcam_figure(
    model: nn.Module,
    loader: Any,
    device: torch.device,
    config: EmotionExperimentConfig,
) -> Path:
    model.eval()
    selected: dict[int, tuple[torch.Tensor, int]] = {}
    for images, labels, indices in loader:
        with torch.inference_mode():
            predicted = model(images.to(device)).argmax(1).cpu()
        for image, label, prediction, source_index in zip(
            images, labels, predicted, indices, strict=True
        ):
            class_index = int(label)
            if prediction == label and class_index not in selected:
                selected[class_index] = (image, int(source_index))
        if len(selected) >= 4:
            break
    if len(selected) < 4:
        raise RuntimeError("Fewer than four correctly classified emotion classes for Grad-CAM")
    selected = dict(list(selected.items())[:4])
    raw = np.load(config.processed_directory / "images.npy", mmap_mode="r")
    cam = EmotionGradCAM(model)
    figure, axes = plt.subplots(2, 4, figsize=(12, 6))
    for column, (class_index, (image, source_index)) in enumerate(selected.items()):
        heatmap = cam.generate(image.unsqueeze(0).to(device), class_index)
        axes[0, column].imshow(raw[source_index], cmap="gray")
        axes[0, column].set_title(CLASS_NAMES[class_index])
        axes[1, column].imshow(raw[source_index], cmap="gray")
        axes[1, column].imshow(heatmap, cmap="jet", alpha=0.45)
        axes[0, column].axis("off")
        axes[1, column].axis("off")
    cam.close()
    figure.suptitle(f"Grad-CAM: {config.experiment_name}")
    figure.tight_layout()
    path = config.figures_directory / f"{config.experiment_name}_gradcam.png"
    figure.savefig(path, dpi=180)
    plt.close(figure)
    (
        config.metrics_directory / f"{config.experiment_name}_gradcam_examples.json"
    ).write_text(
        json.dumps(
            [
                {
                    "class_index": class_index,
                    "class_name": CLASS_NAMES[class_index],
                    "source_index": source_index,
                }
                for class_index, (_image, source_index) in selected.items()
            ],
            indent=2,
        ),
        encoding="utf-8",
    )
    return path
