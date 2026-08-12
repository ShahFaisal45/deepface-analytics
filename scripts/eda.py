"""Create the core exploratory data-analysis figures from faces.csv."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=Path("data/processed/faces.csv"))
    parser.add_argument("--output", type=Path, default=Path("reports/figures/eda"))
    args = parser.parse_args()
    frame = pd.read_csv(args.csv)
    args.output.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    label_columns = ["emotion", "age", "gender", "mask", "eyeglasses"]
    availability = frame[label_columns].notna().sum().sort_values()
    availability.plot.barh(title="Available labels by task")
    plt.tight_layout()
    plt.savefig(args.output / "label_availability.png", dpi=180)
    plt.close()

    for column in ["emotion", "gender", "mask", "eyeglasses", "split"]:
        if column not in frame or frame[column].dropna().empty:
            continue
        order = frame[column].value_counts().index
        sns.countplot(data=frame, x=column, order=order)
        plt.title(f"{column.title()} distribution")
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()
        plt.savefig(args.output / f"{column}_distribution.png", dpi=180)
        plt.close()

    if "age" in frame and not frame["age"].dropna().empty:
        sns.histplot(frame["age"].dropna(), bins=30, kde=True)
        plt.title("Age distribution")
        plt.tight_layout()
        plt.savefig(args.output / "age_distribution.png", dpi=180)
        plt.close()

    print(frame[label_columns].describe(include="all").transpose())


if __name__ == "__main__":
    main()

