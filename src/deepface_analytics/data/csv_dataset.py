"""Simple CSV-based dataset used by the academic training pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

EMOTIONS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
EMOTION_TO_INDEX = {name: index for index, name in enumerate(EMOTIONS)}
TASKS = ["emotion", "age", "gender", "mask", "eyeglasses"]


class FaceAttributesDataset(Dataset[dict[str, Any]]):
    """Load aligned face images and any available task labels from a CSV file.

    Expected columns are image_path, split, emotion, age, gender, mask, and
    eyeglasses. Empty label cells are allowed and ignored by the multi-task loss.
    """

    def __init__(
        self,
        csv_file: str | Path,
        image_directory: str | Path,
        split: str,
        transform: Any = None,
    ) -> None:
        frame = pd.read_csv(csv_file)
        required = {"image_path", "split"}
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"CSV is missing required columns: {sorted(missing)}")
        self.frame = frame.loc[frame["split"] == split].reset_index(drop=True)
        self.image_directory = Path(image_directory)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.frame.iloc[index]
        with Image.open(self.image_directory / str(row["image_path"])) as image:
            image = image.convert("RGB")
            tensor = self.transform(image) if self.transform else image

        labels: dict[str, torch.Tensor] = {}
        valid: dict[str, torch.Tensor] = {}
        for task in TASKS:
            value = row.get(task)
            available = pd.notna(value)
            valid[task] = torch.tensor(available, dtype=torch.bool)
            if task == "emotion":
                labels[task] = torch.tensor(
                    EMOTION_TO_INDEX.get(str(value).lower(), -1), dtype=torch.long
                )
            elif task == "age":
                labels[task] = torch.tensor(float(value) if available else -1.0)
            else:
                labels[task] = torch.tensor(int(value) if available else -1, dtype=torch.long)

        return {
            "image": tensor,
            "labels": labels,
            "valid": valid,
            "image_path": str(row["image_path"]),
        }

