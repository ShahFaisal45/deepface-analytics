"""Evaluation and figures for UTKFace age and gender experiments."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from torch import nn

from deepface_analytics.training.age_gender import AgeGenderExperimentConfig


def evaluate(
    model: nn.Module,
    loader: Any,
    config: AgeGenderExperimentConfig,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    targets, predictions, probabilities = [], [], []
    with torch.inference_mode():
        for images, target_dict, _indices in loader:
            output = model(images.to(device)).cpu()
            target = target_dict[config.task]
            targets.extend(target.tolist())
            if config.task == "gender":
                probability = output.softmax(1)[:, 1]
                probabilities.extend(probability.tolist())
                predictions.extend(output.argmax(1).tolist())
            else:
                predictions.extend(output.tolist())
    if config.task == "gender":
        metrics = {
            "accuracy": float(accuracy_score(targets, predictions)),
            "precision": float(precision_score(targets, predictions, zero_division=0)),
            "recall": float(recall_score(targets, predictions, zero_division=0)),
            "f1": float(f1_score(targets, predictions, zero_division=0)),
            "roc_auc": float(roc_auc_score(targets, probabilities)),
        }
        matrix = confusion_matrix(targets, predictions)
        _confusion_figure(matrix, config)
    else:
        metrics = {
            "mae": float(mean_absolute_error(targets, predictions)),
            "rmse": float(mean_squared_error(targets, predictions) ** 0.5),
            "r2": float(r2_score(targets, predictions)),
        }
        _age_figures(targets, predictions, config)
    config.metrics_directory.mkdir(parents=True, exist_ok=True)
    (
        config.metrics_directory / f"{config.experiment_name}_test_metrics.json"
    ).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def plot_history(
    config: AgeGenderExperimentConfig, history: list[dict[str, Any]]
) -> None:
    config.figures_directory.mkdir(parents=True, exist_ok=True)
    metric = "f1" if config.task == "gender" else "mae"
    for name in ("loss", metric):
        figure, axis = plt.subplots(figsize=(7, 4))
        epochs = [record["epoch"] for record in history]
        axis.plot(epochs, [r["train"][name] for r in history], marker="o", label="train")
        axis.plot(
            epochs,
            [r["validation"][name] for r in history],
            marker="o",
            label="validation",
        )
        axis.set_xlabel("Epoch")
        axis.set_ylabel(name.upper())
        axis.legend()
        figure.tight_layout()
        figure.savefig(
            config.figures_directory / f"{config.experiment_name}_{name}.png", dpi=180
        )
        plt.close(figure)


def _confusion_figure(matrix: np.ndarray, config: AgeGenderExperimentConfig) -> None:
    figure, axis = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["male", "female"],
        yticklabels=["male", "female"],
        ax=axis,
    )
    axis.set_xlabel("Predicted")
    axis.set_ylabel("True")
    figure.tight_layout()
    figure.savefig(
        config.figures_directory / f"{config.experiment_name}_confusion_matrix.png",
        dpi=180,
    )
    plt.close(figure)


def _age_figures(
    targets: list[float], predictions: list[float], config: AgeGenderExperimentConfig
) -> None:
    figure, axis = plt.subplots(figsize=(6, 6))
    axis.scatter(targets, predictions, alpha=0.2, s=8)
    axis.plot([0, 116], [0, 116], "r--")
    axis.set_xlabel("True age")
    axis.set_ylabel("Predicted age")
    figure.tight_layout()
    figure.savefig(
        config.figures_directory / f"{config.experiment_name}_predictions.png", dpi=180
    )
    plt.close(figure)
    errors = np.asarray(predictions) - np.asarray(targets)
    figure, axis = plt.subplots(figsize=(7, 4))
    sns.histplot(errors, bins=40, kde=True, ax=axis)
    axis.set_xlabel("Prediction error (years)")
    figure.tight_layout()
    figure.savefig(
        config.figures_directory / f"{config.experiment_name}_errors.png", dpi=180
    )
    plt.close(figure)


class GenderGradCAM:
    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self.forward_hook = model.gradcam_layer.register_forward_hook(self._forward)
        self.backward_hook = model.gradcam_layer.register_full_backward_hook(self._backward)

    def _forward(self, _module: nn.Module, _inputs: Any, output: torch.Tensor) -> None:
        self.activations = output

    def _backward(self, _module: nn.Module, _inputs: Any, output: Any) -> None:
        self.gradients = output[0]

    def generate(self, image: torch.Tensor, class_index: int) -> np.ndarray:
        self.model.zero_grad(set_to_none=True)
        self.model(image)[:, class_index].sum().backward()
        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM hooks failed")
        weights = self.gradients.mean((2, 3), keepdim=True)
        heatmap = torch.relu((weights * self.activations).sum(1, keepdim=True))
        heatmap = nn.functional.interpolate(
            heatmap, image.shape[-2:], mode="bilinear", align_corners=False
        )[0, 0]
        heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
        return heatmap.detach().cpu().numpy()


def generate_gender_gradcam(
    model: nn.Module,
    loader: Any,
    config: AgeGenderExperimentConfig,
    device: torch.device,
) -> Path:
    model.eval()
    selected = []
    for images, targets, _ in loader:
        with torch.inference_mode():
            predictions = model(images.to(device)).argmax(1).cpu()
        for image, target, prediction in zip(
            images, targets["gender"], predictions, strict=True
        ):
            if prediction == target and int(target) not in [item[1] for item in selected]:
                selected.append((image, int(target)))
        if len(selected) == 2:
            break
    cam = GenderGradCAM(model)
    figure, axes = plt.subplots(2, 2, figsize=(7, 7))
    for column, (image, label) in enumerate(selected):
        raw = image.permute(1, 2, 0).numpy()
        raw = (raw - raw.min()) / (raw.max() - raw.min() + 1e-8)
        heatmap = cam.generate(image.unsqueeze(0).to(device), label)
        axes[0, column].imshow(raw)
        axes[0, column].set_title(["male", "female"][label])
        axes[1, column].imshow(raw)
        axes[1, column].imshow(heatmap, cmap="jet", alpha=0.45)
        axes[0, column].axis("off")
        axes[1, column].axis("off")
    path = config.figures_directory / f"{config.experiment_name}_gradcam.png"
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)
    return path
