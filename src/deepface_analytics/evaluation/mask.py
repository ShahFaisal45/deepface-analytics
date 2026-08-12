"""Evaluation, visualization, and Grad-CAM for mask classifiers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from PIL import Image
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, classification_report,
    confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
    roc_curve,
)
from torch import nn

from deepface_analytics.data.mask import CLASS_NAMES


def predict(model: nn.Module, loader: Any, device: torch.device
            ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    targets, predictions, scores, indices = [], [], [], []
    with torch.no_grad():
        for images, labels, batch_indices in loader:
            probabilities = model(images.to(device)).softmax(1).cpu().numpy()
            targets.extend(labels.numpy())
            predictions.extend(probabilities.argmax(1))
            scores.extend(probabilities[:, 1])
            indices.extend(batch_indices.numpy())
    return map(np.asarray, (targets, predictions, scores, indices))  # type: ignore[return-value]


def compute_metrics(targets: np.ndarray, predictions: np.ndarray,
                    scores: np.ndarray) -> dict[str, Any]:
    matrix = confusion_matrix(targets, predictions, labels=[0, 1])
    normalized = confusion_matrix(targets, predictions, labels=[0, 1],
                                  normalize="true")
    return {
        "accuracy": float(accuracy_score(targets, predictions)),
        "precision": float(precision_score(targets, predictions, zero_division=0)),
        "recall": float(recall_score(targets, predictions, zero_division=0)),
        "f1": float(f1_score(targets, predictions, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(targets, predictions)),
        "roc_auc": float(roc_auc_score(targets, scores)),
        "confusion_matrix": matrix.tolist(),
        "normalized_confusion_matrix": normalized.tolist(),
        "classification_report": classification_report(
            targets, predictions, labels=[0, 1], target_names=list(CLASS_NAMES),
            output_dict=True, zero_division=0,
        ),
    }


def plot_history(history: list[dict[str, Any]], output: Path, name: str) -> None:
    output.mkdir(parents=True, exist_ok=True)
    epochs = [row["epoch"] for row in history]
    for key, title, filename in (
        ("loss", "Training and Validation Loss", "loss_curve"),
        ("f1", "Training and Validation F1", "f1_curve"),
    ):
        plt.figure(figsize=(7, 4))
        plt.plot(epochs, [row["train"][key] for row in history], label="train")
        plt.plot(epochs, [row["validation"][key] for row in history], label="validation")
        plt.xlabel("Epoch")
        plt.ylabel(key.upper())
        plt.title(title)
        plt.legend()
        plt.tight_layout()
        plt.savefig(output / f"{name}_{filename}.png", dpi=180)
        plt.close()


def plot_evaluation(metrics: dict[str, Any], targets: np.ndarray,
                    scores: np.ndarray, output: Path, name: str) -> None:
    for normalized, key, suffix in (
        (False, "confusion_matrix", "confusion_matrix"),
        (True, "normalized_confusion_matrix", "normalized_confusion_matrix"),
    ):
        plt.figure(figsize=(5, 4))
        sns.heatmap(np.asarray(metrics[key]), annot=True,
                    fmt=".2f" if normalized else "d", cmap="Blues",
                    xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
        plt.xlabel("Predicted")
        plt.ylabel("True")
        plt.tight_layout()
        plt.savefig(output / f"{name}_{suffix}.png", dpi=180)
        plt.close()
    false_positive, true_positive, _ = roc_curve(targets, scores)
    plt.figure(figsize=(5, 4))
    plt.plot(false_positive, true_positive,
             label=f"AUC = {metrics['roc_auc']:.3f}")
    plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.xlabel("False-positive rate")
    plt.ylabel("True-positive rate")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output / f"{name}_roc_curve.png", dpi=180)
    plt.close()


def plot_predictions(dataset: Any, targets: np.ndarray, predictions: np.ndarray,
                     scores: np.ndarray, indices: np.ndarray, output: Path,
                     name: str) -> None:
    for correct, suffix in ((True, "correct_predictions"), (False, "incorrect_predictions")):
        selected = np.flatnonzero((targets == predictions) == correct)[:12]
        fig, axes = plt.subplots(3, 4, figsize=(11, 8))
        for axis, position in zip(axes.flat, selected):
            row = dataset.frame.iloc[int(indices[position])]
            with Image.open(row["image_path"]) as image:
                axis.imshow(image.convert("RGB"))
            confidence = scores[position] if predictions[position] == 1 else 1 - scores[position]
            axis.set_title(
                f"T: {CLASS_NAMES[targets[position]]}\n"
                f"P: {CLASS_NAMES[predictions[position]]} ({confidence:.2f})",
                fontsize=8,
            )
            axis.axis("off")
        for axis in axes.flat[len(selected):]:
            axis.axis("off")
        plt.tight_layout()
        plt.savefig(output / f"{name}_{suffix}.png", dpi=180)
        plt.close()


def generate_gradcam(model: nn.Module, dataset: Any, device: torch.device,
                     output: Path, name: str) -> list[Path]:
    """Generate one correctly predicted Grad-CAM example per semantic class."""
    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []
    handles = [
        model.gradcam_layer.register_forward_hook(
            lambda _module, _inputs, result: activations.append(result)
        ),
        model.gradcam_layer.register_full_backward_hook(
            lambda _module, _grad_input, grad_output: gradients.append(grad_output[0])
        ),
    ]
    paths: list[Path] = []
    model.eval()
    try:
        for wanted in (0, 1):
            for index in range(len(dataset)):
                tensor, label, _ = dataset[index]
                if label != wanted:
                    continue
                activations.clear()
                gradients.clear()
                tensor = tensor.unsqueeze(0).to(device)
                model.zero_grad(set_to_none=True)
                logits = model(tensor)
                if int(logits.argmax(1)) != wanted:
                    continue
                logits[0, wanted].backward()
                weights = gradients[-1].mean(dim=(2, 3), keepdim=True)
                cam = (weights * activations[-1]).sum(1).relu()
                cam = torch.nn.functional.interpolate(
                    cam.unsqueeze(1), size=tensor.shape[-2:],
                    mode="bilinear", align_corners=False,
                )[0, 0]
                cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
                row = dataset.frame.iloc[index]
                with Image.open(row["image_path"]) as image:
                    rgb = np.asarray(image.convert("RGB").resize(
                        (tensor.shape[-1], tensor.shape[-2])
                    ))
                plt.figure(figsize=(4, 4))
                plt.imshow(rgb)
                plt.imshow(cam.detach().cpu(), cmap="jet", alpha=.42)
                plt.axis("off")
                plt.title(CLASS_NAMES[wanted].replace("_", " ").title())
                path = output / f"{name}_gradcam_{CLASS_NAMES[wanted]}.png"
                plt.tight_layout()
                plt.savefig(path, dpi=180, bbox_inches="tight")
                plt.close()
                paths.append(path)
                break
    finally:
        for handle in handles:
            handle.remove()
    return paths


def save_metrics(path: Path, metrics: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

