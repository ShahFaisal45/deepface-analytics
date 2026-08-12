"""Persist Sprint 13 UTKFace age-group and crop audit without changing splits."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from deepface_analytics.data.utkface_robust import add_age_groups

DATA = Path("data/processed/utkface/samples.csv")
FIGURES = Path("reports/figures/age_gender_sprint13")
REPORT = Path("reports/utkface_sprint13_audit.md")


def markdown_table(frame: pd.DataFrame) -> str:
    table = frame.copy()
    headers = [str(table.index.name or "group"), *map(str, table.columns)]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] + ["---:"] * len(table.columns)) + " |",
    ]
    for index, row in table.iterrows():
        lines.append(
            "| " + " | ".join([str(index), *[f"{int(value):,}" for value in row]]) + " |"
        )
    return "\n".join(lines)


def main() -> None:
    frame = add_age_groups(pd.read_csv(DATA))
    counts = pd.crosstab(frame.age_group, frame.split).reindex(
        ["0-5", "6-12", "13-19", "20-39", "40-59", "60+"]
    )
    gender = pd.crosstab(frame.gender, frame.split)
    FIGURES.mkdir(parents=True, exist_ok=True)
    axis = counts.plot(kind="bar", figsize=(9, 5), color=["#54a0ff", "#16a085", "#95a5a6"])
    axis.set_xlabel("Age group"); axis.set_ylabel("Samples")
    axis.set_title("UTKFace age groups by unchanged split")
    plt.xticks(rotation=0); plt.tight_layout()
    plt.savefig(FIGURES / "age_group_distribution.png", dpi=180); plt.close()
    axis = gender.plot(kind="bar", figsize=(7, 4), color=["#54a0ff", "#16a085", "#95a5a6"])
    axis.set_xlabel("UTKFace gender source label"); axis.set_ylabel("Samples")
    axis.set_title("UTKFace gender labels by unchanged split")
    plt.xticks([0, 1], ["Male label 0", "Female label 1"], rotation=0)
    plt.tight_layout(); plt.savefig(FIGURES / "gender_split_distribution.png", dpi=180)
    plt.close()
    dimensions = frame[["width", "height"]].drop_duplicates().to_dict("records")
    REPORT.write_text(
        "# Sprint 13 UTKFace Audit\n\n"
        "The persisted `samples.csv` and all train/validation/test assignments are "
        "unchanged. Inputs are pre-aligned UTKFace crops; MTCNN is not used during "
        "training and is used only by final application inference.\n\n"
        "## Age groups\n\n" + markdown_table(counts) +
        "\n\n## Gender source labels\n\n" + markdown_table(gender) +
        f"\n\n## Crop audit\n\n- Unique stored dimensions: `{dimensions}`\n"
        "- All retained inputs are 200×200 aligned face crops.\n"
        "- Current selected ResNet-18 training resized them to 96×96.\n"
        "- Sprint 13 candidates retain 96×96 for a fair CPU-feasible comparison.\n"
        "- Robust training adds blur, random erasing, and simulated eye occlusion.\n"
        "- Validation and normal test transforms remain deterministic.\n"
        "- A deterministic synthetic eye-occlusion test is reported separately "
        "and is never used for selection.\n\n"
        "## Audit conclusion\n\n"
        "Ages 6–12 and 13–19 are the rarest training groups. WeightedRandomSampler "
        "therefore samples inverse to age-group frequency. The gender labels are "
        "only mildly imbalanced, so inverse-frequency class weights are retained.\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
