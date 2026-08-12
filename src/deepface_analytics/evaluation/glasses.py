"""Metrics and figures for imbalanced eyeglasses classification."""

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
    accuracy_score, average_precision_score, balanced_accuracy_score,
    classification_report, confusion_matrix, f1_score, precision_recall_curve,
    precision_score, recall_score, roc_auc_score, roc_curve,
)

CLASS_NAMES = ("no_glasses", "glasses")


def predict(model, loader, device):
    model.eval()
    targets, scores, indices = [], [], []
    with torch.no_grad():
        for images, labels, batch_indices in loader:
            probabilities = model(images.to(device)).softmax(1)[:, 1].cpu().numpy()
            targets.extend(labels.numpy()); scores.extend(probabilities)
            indices.extend(batch_indices.numpy())
    return np.asarray(targets), np.asarray(scores), np.asarray(indices)


def metrics_at(targets: np.ndarray, scores: np.ndarray, threshold: float
               ) -> dict[str, Any]:
    predictions = (scores >= threshold).astype(int)
    matrix = confusion_matrix(targets, predictions, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    return {
        "threshold": threshold, "accuracy": float(accuracy_score(targets, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(targets, predictions)),
        "precision": float(precision_score(targets, predictions, zero_division=0)),
        "recall": float(recall_score(targets, predictions, zero_division=0)),
        "f1": float(f1_score(targets, predictions, zero_division=0)),
        "macro_f1": float(f1_score(targets, predictions, average="macro")),
        "weighted_f1": float(f1_score(targets, predictions, average="weighted")),
        "roc_auc": float(roc_auc_score(targets, scores)),
        "pr_auc": float(average_precision_score(targets, scores)),
        "specificity": float(tn / (tn + fp)),
        "confusion_matrix": matrix.tolist(),
        "normalized_confusion_matrix": confusion_matrix(
            targets, predictions, labels=[0, 1], normalize="true"
        ).tolist(),
        "classification_report": classification_report(
            targets, predictions, labels=[0, 1], target_names=CLASS_NAMES,
            output_dict=True, zero_division=0,
        ),
    }


def create_figures(history, targets, scores, indices, dataset, output: Path,
                   name: str, threshold: float) -> None:
    output.mkdir(parents=True, exist_ok=True)
    epochs = [row["epoch"] for row in history]
    for key in ("loss", "f1"):
        plt.figure(figsize=(7, 4))
        plt.plot(epochs, [row["train"][key] for row in history], label="train")
        plt.plot(epochs, [row["validation"][key] for row in history], label="validation")
        plt.legend(); plt.xlabel("Epoch"); plt.ylabel(key.upper())
        plt.tight_layout(); plt.savefig(output / f"{name}_{key}_curve.png", dpi=180)
        plt.close()
    predictions = (scores >= threshold).astype(int)
    for normalize, suffix in ((None, "confusion_matrix"),
                              ("true", "normalized_confusion_matrix")):
        matrix = confusion_matrix(targets, predictions, labels=[0, 1],
                                  normalize=normalize)
        plt.figure(figsize=(5, 4))
        sns.heatmap(matrix, annot=True, fmt="d" if normalize is None else ".3f",
                    xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, cmap="Blues")
        plt.tight_layout(); plt.savefig(output / f"{name}_{suffix}.png", dpi=180)
        plt.close()
    fpr, tpr, _ = roc_curve(targets, scores)
    precision, recall, _ = precision_recall_curve(targets, scores)
    for x, y, xlabel, ylabel, suffix in (
        (fpr, tpr, "False-positive rate", "True-positive rate", "roc_curve"),
        (recall, precision, "Recall", "Precision", "precision_recall_curve"),
    ):
        plt.figure(figsize=(5, 4)); plt.plot(x, y)
        plt.xlabel(xlabel); plt.ylabel(ylabel); plt.tight_layout()
        plt.savefig(output / f"{name}_{suffix}.png", dpi=180); plt.close()
    plt.figure(figsize=(7, 4))
    sns.histplot(x=scores, hue=np.asarray([CLASS_NAMES[x] for x in targets]),
                 bins=30, stat="density", common_norm=False)
    plt.axvline(threshold, color="black", linestyle="--")
    plt.tight_layout(); plt.savefig(output / f"{name}_confidence_distribution.png", dpi=180)
    plt.close()
    groups = {
        "correct_both_classes": np.flatnonzero(targets == predictions),
        "false_positives": np.flatnonzero((targets == 0) & (predictions == 1)),
        "false_negatives": np.flatnonzero((targets == 1) & (predictions == 0)),
    }
    for suffix, selected in groups.items():
        if suffix == "correct_both_classes":
            selected = np.concatenate([
                np.flatnonzero((targets == 0) & (predictions == 0))[:6],
                np.flatnonzero((targets == 1) & (predictions == 1))[:6],
            ])
        else:
            selected = selected[:12]
        fig, axes = plt.subplots(3, 4, figsize=(10, 8))
        for axis, position in zip(axes.flat, selected):
            row = dataset.frame.iloc[int(indices[position])]
            with Image.open(row["image_path"]) as image:
                axis.imshow(image.convert("RGB"))
            axis.set_title(f"T:{targets[position]} P:{predictions[position]} "
                           f"p={scores[position]:.2f}", fontsize=8)
            axis.axis("off")
        for axis in axes.flat[len(selected):]: axis.axis("off")
        plt.tight_layout(); plt.savefig(output / f"{name}_{suffix}.png", dpi=180)
        plt.close()


def generate_gradcam(model, dataset, device, output: Path, name: str) -> list[Path]:
    activations, gradients, paths = [], [], []
    handles = [
        model.gradcam_layer.register_forward_hook(
            lambda _m, _i, value: activations.append(value)),
        model.gradcam_layer.register_full_backward_hook(
            lambda _m, _i, value: gradients.append(value[0])),
    ]
    model.eval()
    try:
        for wanted in (0, 1):
            for index in range(len(dataset)):
                image, label, _ = dataset[index]
                if label != wanted: continue
                activations.clear(); gradients.clear()
                tensor = image.unsqueeze(0).to(device)
                model.zero_grad(set_to_none=True)
                logits = model(tensor)
                if int(logits.argmax(1)) != wanted: continue
                logits[0, wanted].backward()
                weights = gradients[-1].mean((2, 3), keepdim=True)
                cam = (weights * activations[-1]).sum(1).relu()
                cam = torch.nn.functional.interpolate(
                    cam.unsqueeze(1), tensor.shape[-2:], mode="bilinear",
                    align_corners=False)[0, 0]
                cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
                row = dataset.frame.iloc[index]
                with Image.open(row["image_path"]) as source:
                    rgb = source.convert("RGB").resize(
                        (tensor.shape[-1], tensor.shape[-2]))
                plt.figure(figsize=(4, 4)); plt.imshow(rgb)
                plt.imshow(cam.detach().cpu(), cmap="jet", alpha=.42)
                plt.axis("off"); plt.title(CLASS_NAMES[wanted])
                path = output / f"{name}_gradcam_{CLASS_NAMES[wanted]}.png"
                plt.tight_layout(); plt.savefig(path, dpi=180, bbox_inches="tight")
                plt.close(); paths.append(path); break
    finally:
        for handle in handles: handle.remove()
    return paths


def save_json(path: Path, values: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(values, indent=2), encoding="utf-8")

