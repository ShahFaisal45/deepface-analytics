"""EDA figures and summary for the validated UTKFace collection."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from PIL import Image

from deepface_analytics.data.utkface import UTKFaceConfig


def generate_utkface_eda(
    frame: pd.DataFrame, statistics: dict[str, Any], config: UTKFaceConfig
) -> None:
    config.figures_directory.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    figure, axis = plt.subplots(figsize=(10, 5))
    sns.histplot(frame["age"], bins=40, kde=True, ax=axis)
    axis.set_title("UTKFace age distribution")
    figure.tight_layout()
    figure.savefig(config.figures_directory / "age_distribution.png", dpi=180)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(6, 4))
    gender_names = frame["gender"].map({0: "male", 1: "female"})
    sns.countplot(x=gender_names, ax=axis)
    axis.set_title("UTKFace gender-label distribution")
    figure.tight_layout()
    figure.savefig(config.figures_directory / "gender_distribution.png", dpi=180)
    plt.close(figure)

    sampled = (
        frame.assign(age_band=pd.cut(frame["age"], bins=8))
        .groupby(["age_band", "gender"], observed=True, group_keys=False)
        .sample(n=1, random_state=config.seed)
        .head(16)
    )
    figure, axes = plt.subplots(4, 4, figsize=(10, 10))
    for axis, (_, row) in zip(axes.flat, sampled.iterrows(), strict=False):
        with Image.open(row["image_path"]) as image:
            axis.imshow(image.convert("RGB"))
        axis.set_title(f"Age {row['age']} | gender {row['gender']}")
        axis.axis("off")
    for axis in axes.flat[len(sampled) :]:
        axis.axis("off")
    figure.tight_layout()
    figure.savefig(config.figures_directory / "sample_images.png", dpi=180)
    plt.close(figure)

    invalid = pd.read_csv(config.processed_directory / "invalid_samples.csv")
    figure, axis = plt.subplots(figsize=(8, 4))
    if invalid.empty:
        axis.text(0.5, 0.5, "No invalid or corrupted images", ha="center", va="center")
        axis.axis("off")
    else:
        invalid["reason"].value_counts().head(10).plot.barh(ax=axis)
        axis.set_title("Invalid image reasons")
    figure.tight_layout()
    figure.savefig(config.figures_directory / "invalid_images.png", dpi=180)
    plt.close(figure)

    split_counts = frame.groupby(["split", "gender"]).size().unstack(fill_value=0)
    split_counts.to_csv(config.processed_directory / "split_gender_counts.csv")
    config.summary_path.parent.mkdir(parents=True, exist_ok=True)
    config.summary_path.write_text(
        f"""# UTKFace Dataset Summary

- Canonical collection: `{statistics['collection']}`
- Archive entries: {statistics['archive']['entries']:,}
- Canonical collection images: {statistics['archive_collection_images']:,}
- Valid unique samples: {statistics['valid_unique_samples']:,}
- Invalid/corrupted samples: {statistics['invalid_samples']:,}
- Duplicate groups: {statistics['duplicate_groups']:,}
- Duplicate occurrences excluded: {statistics['duplicate_occurrences_excluded']:,}
- Age range: {statistics['age']['minimum']}–{statistics['age']['maximum']}
- Mean age: {statistics['age']['mean']:.2f}
- Median age: {statistics['age']['median']:.2f}

## Splits

| Split | Samples |
|---|---:|
| Train | {statistics['split_counts']['train']:,} |
| Validation | {statistics['split_counts']['validation']:,} |
| Test | {statistics['split_counts']['test']:,} |

## Gender labels

UTKFace encodes `0` as male and `1` as female. These are source-dataset
labels and should not be interpreted as inferred gender identity.

| Label | Samples |
|---|---:|
| Male (0) | {statistics['gender_counts'].get(0, 0):,} |
| Female (1) | {statistics['gender_counts'].get(1, 0):,} |
""",
        encoding="utf-8",
    )

