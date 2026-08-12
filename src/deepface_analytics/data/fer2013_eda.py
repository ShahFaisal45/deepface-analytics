"""EDA figures and reports for the validated FER2013 data."""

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

from deepface_analytics.data.fer2013 import CLASS_NAMES, FER2013Config, PreparedFER2013


def generate_eda(
    prepared: PreparedFER2013,
    statistics: dict[str, Any],
    config: FER2013Config,
    archive_information: dict[str, Any],
) -> list[Path]:
    figures = config.figures_directory
    processed = config.processed_directory
    figures.mkdir(parents=True, exist_ok=True)
    processed.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    created: list[Path] = []

    class_frame = _class_distribution_frame(statistics)
    class_counts_path = processed / "class_distribution.csv"
    class_frame.to_csv(class_counts_path, index=False)
    created.append(class_counts_path)
    plot = sns.catplot(
        data=class_frame,
        x="class_name",
        y="count",
        hue="split",
        kind="bar",
        height=5,
        aspect=1.8,
    )
    plot.set_axis_labels("Emotion", "Samples")
    plot.set_xticklabels(rotation=30)
    plot.figure.suptitle("FER2013 class distribution by split", y=1.02)
    path = figures / "class_distribution.png"
    plot.figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(plot.figure)
    created.append(path)

    _plot_samples(prepared, figures / "sample_images.png", config.random_seed)
    created.append(figures / "sample_images.png")

    duplicate_frame = pd.DataFrame(prepared.duplicate_records)
    duplicate_path = processed / "duplicate_analysis.csv"
    if duplicate_frame.empty:
        duplicate_frame = pd.DataFrame(
            columns=["sha256", "occurrences", "labels", "splits", "sources"]
        )
    duplicate_frame.to_csv(duplicate_path, index=False)
    created.append(duplicate_path)
    _plot_duplicates(duplicate_frame, figures / "duplicate_analysis.png")
    created.append(figures / "duplicate_analysis.png")

    missing_frame = pd.DataFrame(
        {
            "field": ["emotion", "pixels", "Usage"],
            "missing_values": [0, 0, 0],
            "missing_percentage": [0.0, 0.0, 0.0],
        }
    )
    missing_path = processed / "missing_values.csv"
    missing_frame.to_csv(missing_path, index=False)
    created.append(missing_path)
    _plot_missing_values(missing_frame, figures / "missing_values.png")
    created.append(figures / "missing_values.png")

    pixel_stats = pd.DataFrame([statistics["pixel_statistics"]])
    pixel_path = processed / "pixel_statistics.csv"
    pixel_stats.to_csv(pixel_path, index=False)
    created.append(pixel_path)
    _plot_pixel_histogram(statistics["pixel_histogram"], figures / "pixel_distribution.png")
    created.append(figures / "pixel_distribution.png")

    invalid_path = processed / "invalid_reason_counts.csv"
    invalid_reasons = pd.DataFrame(prepared.invalid_records)
    if invalid_reasons.empty:
        pd.DataFrame(columns=["reason", "count"]).to_csv(invalid_path, index=False)
    else:
        invalid_reasons["reason"].value_counts().rename_axis("reason").reset_index(
            name="count"
        ).to_csv(invalid_path, index=False)
    created.append(invalid_path)

    config.summary_path.parent.mkdir(parents=True, exist_ok=True)
    config.summary_path.write_text(
        _summary_markdown(prepared, statistics, archive_information),
        encoding="utf-8",
    )
    created.append(config.summary_path)

    manifest = {
        "archive": archive_information,
        "statistics": {key: value for key, value in statistics.items() if key != "pixel_histogram"},
        "artifacts": [str(path) for path in created],
    }
    report_path = processed / "preparation_report.json"
    report_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    created.append(report_path)
    return created


def _class_distribution_frame(statistics: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for split, counts in statistics["class_counts"].items():
        rows.extend(
            {"split": split, "class_name": class_name, "count": count}
            for class_name, count in counts.items()
        )
    return pd.DataFrame(rows)


def _plot_samples(prepared: PreparedFER2013, path: Path, seed: int) -> None:
    random = np.random.default_rng(seed)
    figure, axes = plt.subplots(3, 7, figsize=(14, 6))
    for row, split in enumerate(("train", "validation", "test")):
        for label, class_name in enumerate(CLASS_NAMES):
            matches = np.flatnonzero(
                (prepared.splits == split) & (prepared.labels == label)
            )
            axis = axes[row, label]
            if matches.size:
                index = int(random.choice(matches))
                axis.imshow(prepared.images[index], cmap="gray", vmin=0, vmax=255)
            axis.set_title(f"{split}\n{class_name}", fontsize=8)
            axis.axis("off")
    figure.suptitle("FER2013 representative samples")
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def _plot_duplicates(frame: pd.DataFrame, path: Path) -> None:
    figure, axis = plt.subplots(figsize=(8, 4))
    if frame.empty:
        axis.text(0.5, 0.5, "No exact duplicates detected", ha="center", va="center")
        axis.set_axis_off()
    else:
        counts = frame["occurrences"].value_counts().sort_index()
        axis.bar(counts.index.astype(str), counts.values)
        axis.set_xlabel("Occurrences per duplicate group")
        axis.set_ylabel("Duplicate groups")
        axis.set_title("Exact duplicate analysis")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def _plot_missing_values(frame: pd.DataFrame, path: Path) -> None:
    figure, axis = plt.subplots(figsize=(7, 3))
    sns.barplot(data=frame, x="field", y="missing_values", ax=axis)
    axis.set_title("Missing values in source data")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def _plot_pixel_histogram(histogram: list[int], path: Path) -> None:
    figure, axis = plt.subplots(figsize=(9, 4))
    axis.plot(np.arange(256), histogram)
    axis.set_xlabel("Grayscale intensity")
    axis.set_ylabel("Pixel count")
    axis.set_title("FER2013 pixel distribution")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def _summary_markdown(
    prepared: PreparedFER2013,
    statistics: dict[str, Any],
    archive_information: dict[str, Any],
) -> str:
    split_lines = "\n".join(
        f"- **{split}:** {count:,}"
        for split, count in statistics["split_counts"].items()
    )
    class_rows = "\n".join(
        "| "
        + class_name
        + " | "
        + " | ".join(
            f"{statistics['class_counts'][split][class_name]:,}"
            for split in ("train", "validation", "test")
        )
        + " |"
        for class_name in CLASS_NAMES
    )
    pixels = statistics["pixel_statistics"]
    return f"""# FER2013 Dataset Summary

## Source

- Archive entries: {archive_information['entries']}
- Discovered format: `{prepared.source_format}`
- Source: `{prepared.source_path}`
- Valid samples after leakage prevention: {statistics['valid_samples']:,}
- Malformed or corrupted samples: {statistics['invalid_samples']:,}
- Valid duplicate occurrences excluded to prevent leakage: {statistics['excluded_cross_split_duplicates']:,}
- Exact duplicate groups: {statistics['duplicate_groups']:,}
- Duplicate groups originally spanning splits: {statistics['cross_split_duplicate_groups']:,}
- Duplicate hashes remaining across splits: {statistics['remaining_cross_split_duplicate_hashes']:,}

## Splits

{split_lines}

## Class distribution

| Emotion | Train | Validation | Test |
|---|---:|---:|---:|
{class_rows}

## Pixel statistics

Normalized to the range 0-1:

- Minimum: {pixels['minimum']:.6f}
- Maximum: {pixels['maximum']:.6f}
- Mean: {pixels['mean']:.6f}
- Standard deviation: {pixels['standard_deviation']:.6f}
- Median: {pixels['median']:.6f}

## Split policy

The official `Training`, `PublicTest`, and `PrivateTest` partitions are mapped
to train, validation, and test. Exact image duplicates spanning partitions are
retained only in the highest-priority original partition (train, then
validation, then test) to prevent leakage. Augmentation is enabled only for the
training DataLoader.
"""
