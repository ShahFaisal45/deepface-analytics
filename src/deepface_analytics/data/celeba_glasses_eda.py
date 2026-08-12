"""EDA and dataset documentation for CelebA Eyeglasses."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from PIL import Image

from deepface_analytics.data.celeba_glasses import CelebAGlassesConfig


def _save(path: Path) -> None:
    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()


def _grid(frame: pd.DataFrame, path: Path, title_column: str = "class_name") -> None:
    fig, axes = plt.subplots(2, 6, figsize=(13, 5))
    for axis, (_, row) in zip(axes.flat, frame.head(12).iterrows()):
        with Image.open(row["image_path"]) as image:
            axis.imshow(image.convert("RGB"))
        axis.set_title(str(row[title_column]).replace("_", " "), fontsize=8)
        axis.axis("off")
    for axis in axes.flat[len(frame.head(12)):]:
        axis.axis("off")
    _save(path)


def generate_eda(config: CelebAGlassesConfig, frame: pd.DataFrame,
                 statistics: dict) -> list[Path]:
    output = config.figures_directory
    output.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    artifacts: list[Path] = []
    counts = frame["class_name"].value_counts().rename_axis("class_name").reset_index(
        name="count"
    )
    counts["percentage"] = counts["count"] / counts["count"].sum() * 100
    for column, filename, title in (
        ("count", "class_distribution.png", "CelebA Eyeglasses Class Distribution"),
        ("percentage", "class_percentages.png", "CelebA Eyeglasses Percentages"),
    ):
        plt.figure(figsize=(7, 4))
        sns.barplot(data=counts, x="class_name", y=column)
        plt.title(title)
        path = output / filename
        _save(path)
        artifacts.append(path)
    split_counts = frame.groupby(["split", "class_name"]).size().reset_index(name="count")
    plt.figure(figsize=(8, 4))
    sns.barplot(data=split_counts, x="split", y="count", hue="class_name")
    path = output / "split_distribution.png"
    _save(path)
    artifacts.append(path)
    samples = frame.groupby("class_name", group_keys=False).sample(n=6, random_state=42)
    path = output / "representative_samples.png"
    _grid(samples, path)
    artifacts.append(path)
    difficult = frame.sort_values("contrast").groupby(
        "class_name", group_keys=False
    ).head(6).copy()
    difficult["difficulty"] = difficult.apply(
        lambda row: f"{row['class_name']} low contrast={row['contrast']:.1f}", axis=1
    )
    path = output / "difficult_low_contrast_examples.png"
    _grid(difficult, path, "difficulty")
    artifacts.append(path)
    plt.figure(figsize=(7, 4))
    sns.scatterplot(data=frame.sample(min(10000, len(frame)), random_state=42),
                    x="width", y="height", hue="class_name", alpha=.25)
    path = output / "image_size_distribution.png"
    _save(path)
    artifacts.append(path)
    invalid = pd.read_csv(config.processed_directory / "invalid_samples.csv")
    plt.figure(figsize=(8, 4))
    if invalid.empty:
        plt.text(.5, .5, "No invalid, missing, orphan, or unsupported samples",
                 ha="center", va="center")
        plt.axis("off")
    else:
        values = invalid["reason"].value_counts()
        sns.barplot(x=values.values, y=values.index)
    path = output / "invalid_missing_summary.png"
    _save(path)
    artifacts.append(path)
    duplicates = json.loads(
        (config.processed_directory / "duplicates.json").read_text(encoding="utf-8")
    )
    plt.figure(figsize=(7, 4))
    sns.barplot(x=["unique", "duplicates excluded", "split leakage"],
                y=[len(frame), statistics["duplicate_occurrences_excluded"],
                   statistics["remaining_duplicate_split_leakage"]])
    plt.title(f"Duplicate Analysis ({len(duplicates)} groups)")
    path = output / "duplicate_analysis.png"
    _save(path)
    artifacts.append(path)
    rows = "\n".join(
        f"| {key.replace('/', ' / ').replace('_', ' ').title()} | {value:,} |"
        for key, value in statistics["split_class_counts"].items()
    )
    report = f"""# CelebA Eyeglasses Dataset Summary

## Discovered source

- Archive: `{statistics["archive"]["archive"]}`
- Images: `{statistics["image_directory"]}` ({statistics["image_files"]:,} files)
- Attributes: `{statistics["attribute_file"]}` ({statistics["annotation_rows"]:,} rows)
- Official partitions: `{statistics["partition_file"]}` ({statistics["partition_rows"]:,} rows)
- Attribute used: `Eyeglasses` only; `-1 → No Glasses`, `1 → Glasses`.
- ZIP CRC and safe-path validation: passed.

## Integrity

- Valid unique samples: {statistics["valid_unique_samples"]:,}
- Invalid/unreadable: {statistics["invalid_samples"]:,}
- Missing images: {statistics["missing_images"]:,}
- Images without annotations: {statistics["orphan_images"]:,}
- Unsupported files in image directory: {statistics["unsupported_files"]:,}
- Duplicate groups: {statistics["duplicate_groups"]:,}
- Duplicate occurrences excluded: {statistics["duplicate_occurrences_excluded"]:,}
- Cross-partition duplicate groups discovered: {statistics["cross_split_duplicate_groups_discovered"]:,}
- Remaining duplicate leakage after deterministic exclusion: {statistics["remaining_duplicate_split_leakage"]:,}

## Official split and class counts

| Split / class | Samples |
|---|---:|
{rows}

The complete official validation and test partitions are preserved unchanged.

## Training subset and imbalance

Full training imbalance ratio: {statistics["training_imbalance_ratio"]:.3f}:1.
Full training on this two-core CPU was estimated to require several hours per
experiment. The persisted seed-{statistics["training_subset_seed"]} experiment
therefore uses {statistics["training_subset_size"]:,} training images:
{statistics["training_subset_counts"]}. It selects up to
{statistics["positive_limit"]:,} positive images and an equal reproducible
negative sample. This is explicitly a subset experiment and does not claim
full-data training. Its balanced labels avoid introducing artificial
class-weighting; validation and test retain their natural prevalence.

Augmentation is restricted to training and is deliberately mild: horizontal
flip, small affine rotation/translation/zoom, brightness, and contrast. Random
erasing is not used because it could obscure the eye region.

Low-contrast examples are shown as model-independent difficult cases; no test
prediction was used to define them.
"""
    config.summary_path.parent.mkdir(parents=True, exist_ok=True)
    config.summary_path.write_text(report, encoding="utf-8")
    return artifacts + [config.summary_path]
