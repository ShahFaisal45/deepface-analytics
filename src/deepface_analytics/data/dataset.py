from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset

from deepface_analytics.data.schema import Emotion, SampleRecord

EMOTION_TO_INDEX = {emotion: index for index, emotion in enumerate(Emotion)}


class MultiTaskFaceDataset(Dataset[dict[str, Any]]):
    def __init__(
        self,
        records: list[SampleRecord],
        transform: Callable[[Image.Image], Tensor] | None = None,
        root: str | Path = ".",
    ) -> None:
        self.records = records
        self.transform = transform
        self.root = Path(root)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        with Image.open(self.root / record.image_path) as image:
            rgb_image = image.convert("RGB")
            tensor = self.transform(rgb_image) if self.transform else self._to_tensor(rgb_image)

        labels = {
            "emotion": EMOTION_TO_INDEX.get(record.emotion, -1),
            "age": -1.0 if record.age is None else record.age,
            "gender": -1 if record.gender is None else record.gender,
            "mask": -1 if record.mask is None else record.mask,
            "eyeglasses": -1 if record.eyeglasses is None else record.eyeglasses,
        }
        return {
            "image": tensor,
            "labels": {name: torch.tensor(value) for name, value in labels.items()},
            "valid": {
                name: torch.tensor(is_valid, dtype=torch.bool)
                for name, is_valid in record.task_validity().items()
            },
            "sample_id": record.sample_id,
            "source_dataset": record.source_dataset,
        }

    @staticmethod
    def _to_tensor(image: Image.Image) -> Tensor:
        pixels = torch.ByteTensor(torch.ByteStorage.from_buffer(image.tobytes()))
        pixels = pixels.view(image.height, image.width, 3).permute(2, 0, 1)
        return pixels.float().div(255)

