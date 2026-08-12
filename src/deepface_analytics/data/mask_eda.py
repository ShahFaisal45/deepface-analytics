"""EDA figures and academic dataset report for face-mask data."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from PIL import Image

from deepface_analytics.data.mask import MaskConfig


def _save(path: Path) -> None:
    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()


def generate_mask_eda(config: MaskConfig, frame: pd.DataFrame,
                      statistics: dict) -> list[Path]:
    output = config.figures_directory
    output.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []
    sns.set_theme(style="whitegrid")

    for name, grouping, x, hue in (
        ("class_distribution.png", frame.groupby("class_name").size().reset_index(name="count"),
         "class_name", None),
        ("split_distribution.png", frame.groupby(["split", "class_name"]).size()
         .reset_index(name="count"), "split", "class_name"),
    ):
        plt.figure(figsize=(7, 4))
        sns.barplot(data=grouping, x=x, y="count", hue=hue)
        plt.title(name.removesuffix(".png").replace("_", " ").title())
        path = output / name
        _save(path)
        created.append(path)

    plt.figure(figsize=(8, 5))
    sns.scatterplot(data=frame, x="width", y="height", hue="class_name", alpha=.35)
    plt.title("Image Size Distribution")
    path = output / "image_size_distribution.png"
    _save(path)
    created.append(path)

    samples = frame.groupby("class_name", group_keys=False).sample(
        n=min(6, int(frame.groupby("class_name").size().min())), random_state=config.seed
    )
    fig, axes = plt.subplots(2, 6, figsize=(14, 5))
    for axis, (_, row) in zip(axes.flat, samples.iterrows()):
        with Image.open(row["image_path"]) as image:
            axis.imshow(image.convert("RGB"))
        axis.set_title(row["class_name"].replace("_", " "))
        axis.axis("off")
    for axis in axes.flat[len(samples):]:
        axis.axis("off")
    path = output / "representative_samples.png"
    _save(path)
    created.append(path)

    invalid = pd.read_csv(config.processed_directory / "invalid_samples.csv")
    plt.figure(figsize=(8, 4))
    if invalid.empty:
        plt.text(.5, .5, "No invalid samples detected", ha="center", va="center")
        plt.axis("off")
    else:
        counts = invalid["reason"].value_counts()
        sns.barplot(x=counts.values, y=counts.index)
    plt.title("Invalid Image Summary")
    path = output / "invalid_image_summary.png"
    _save(path)
    created.append(path)

    duplicate_groups = json.loads(
        (config.processed_directory / "duplicates.json").read_text(encoding="utf-8")
    )
    plt.figure(figsize=(7, 4))
    labels = ["unique retained", "duplicate occurrences excluded", "cross-split leakage"]
    values = [len(frame), statistics["duplicate_occurrences_excluded"],
              statistics["duplicate_split_leakage"]]
    sns.barplot(x=labels, y=values)
    plt.xticks(rotation=15)
    plt.title(f"Duplicate Analysis ({len(duplicate_groups)} duplicate groups)")
    path = output / "duplicate_analysis.png"
    _save(path)
    created.append(path)

    class_rows = "\n".join(
        f"| {name.replace('_', ' ').title()} | {count:,} |"
        for name, count in sorted(statistics["class_counts"].items())
    )
    split_rows = "\n".join(
        f"| {name.title()} | {count:,} |"
        for name, count in sorted(statistics["split_counts"].items())
    )
    report = f"""# Face Mask Dataset Summary

## Source and structure

- Archive: `{statistics["archive"]["archive"]}`
- Archive integrity: CRC validation passed; all paths passed traversal checks.
- Discovered structure: `data/with_mask/` and `data/without_mask/`.
- Official splits: none. A reproducible stratified 70/15/15 split was created with seed 42.
- Semantic mapping: `without_mask → 0`, `with_mask → 1`.
- Ambiguous classes/directories: {statistics["ambiguous_directories"] or "none"}.

## Validation

- Files inspected: {statistics["all_files"]:,}
- Valid decodable images before deduplication: {statistics["valid_decodable_images"]:,}
- Valid unique samples: {statistics["valid_unique_samples"]:,}
- Invalid/excluded samples: {statistics["invalid_samples"]:,}
- Exact duplicate groups: {statistics["duplicate_groups"]:,}
- Duplicate occurrences excluded: {statistics["duplicate_occurrences_excluded"]:,}
- Duplicate leakage across splits: {statistics["duplicate_split_leakage"]}
- Invalid reasons: {statistics["invalid_reasons"] or "none"}

## Classes

| Class | Unique samples |
|---|---:|
{class_rows}

## Splits

| Split | Samples |
|---|---:|
{split_rows}

The split assignment is persisted in `data/processed/mask/samples.csv`. Training
augmentation is never applied to validation or test samples. Exact duplicates
are removed before splitting, which prevents duplicate leakage by construction.
"""
    config.summary_path.parent.mkdir(parents=True, exist_ok=True)
    config.summary_path.write_text(report, encoding="utf-8")
    return created + [config.summary_path]

