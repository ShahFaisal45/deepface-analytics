"""Sprint 13 UTKFace loading with age-balanced sampling and robust augmentation."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision.transforms import v2

from deepface_analytics.data.utkface import UTKFaceConfig

AGE_GROUP_BINS = [-1, 5, 12, 19, 39, 59, 116]
AGE_GROUP_LABELS = ["0-5", "6-12", "13-19", "20-39", "40-59", "60+"]


def add_age_groups(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["age_group"] = pd.cut(
        result["age"], bins=AGE_GROUP_BINS, labels=AGE_GROUP_LABELS
    ).astype(str)
    return result


class RandomEyeOcclusion:
    """Simulate dark glasses/eye occlusion on an already aligned face tensor."""

    def __init__(self, probability: float = 0.25) -> None:
        self.probability = probability

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        if torch.rand(()) >= self.probability:
            return image
        output = image.clone()
        height, width = output.shape[-2:]
        top = int(height * float(torch.empty(1).uniform_(0.24, 0.31)))
        band_height = max(3, int(height * float(torch.empty(1).uniform_(0.12, 0.19))))
        left = int(width * float(torch.empty(1).uniform_(0.08, 0.18)))
        right = int(width * float(torch.empty(1).uniform_(0.82, 0.92)))
        darkness = float(torch.empty(1).uniform_(0.02, 0.20))
        output[:, top:min(height, top + band_height), left:right] = darkness
        return output


class FixedEyeOcclusion:
    """Deterministic robustness transform used only for an auxiliary test view."""

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        output = image.clone()
        height, width = output.shape[-2:]
        output[:, int(height * .27):int(height * .43),
               int(width * .12):int(width * .88)] = .08
        return output


class RobustUTKFaceDataset(
    Dataset[tuple[torch.Tensor, dict[str, torch.Tensor], int]]
):
    def __init__(
        self,
        config: UTKFaceConfig,
        split: str,
        training: bool = False,
        robust_augmentation: bool = False,
        fixed_eye_occlusion: bool = False,
    ) -> None:
        if training and split != "train":
            raise ValueError("Training augmentation is restricted to train")
        frame = pd.read_csv(config.processed_directory / "samples.csv")
        frame = frame.loc[frame["split"] == split].copy()
        frame["source_index"] = frame.index
        self.frame = add_age_groups(frame.reset_index(drop=True))
        operations: list[Any] = [
            v2.ToImage(),
            v2.Resize((config.image_size, config.image_size), antialias=True),
        ]
        if training:
            augmentation = config.augmentation
            operations.extend([
                v2.RandomHorizontalFlip(float(
                    augmentation.get("horizontal_flip_probability", .5)
                )),
                v2.RandomAffine(
                    float(augmentation.get("rotation_degrees", 8)),
                    translate=(float(augmentation.get("translation_fraction", .05)),) * 2,
                    scale=(
                        float(augmentation.get("scale_minimum", .94)),
                        float(augmentation.get("scale_maximum", 1.06)),
                    ),
                ),
                v2.ColorJitter(
                    brightness=float(augmentation.get("brightness", .12)),
                    contrast=float(augmentation.get("contrast", .12)),
                ),
            ])
            if robust_augmentation:
                operations.extend([
                    v2.RandomApply(
                        [v2.GaussianBlur(kernel_size=5, sigma=(.2, 1.4))],
                        p=float(augmentation.get("blur_probability", .20)),
                    ),
                    v2.ToDtype(torch.float32, scale=True),
                    RandomEyeOcclusion(float(
                        augmentation.get("eye_occlusion_probability", .25)
                    )),
                    v2.RandomErasing(
                        p=float(augmentation.get("erasing_probability", .18)),
                        scale=(.02, .10),
                        ratio=(.5, 2.0),
                        value="random",
                    ),
                ])
        if not any(isinstance(op, v2.ToDtype) for op in operations):
            operations.append(v2.ToDtype(torch.float32, scale=True))
        if fixed_eye_occlusion:
            operations.append(FixedEyeOcclusion())
        operations.append(v2.Normalize(
            config.normalization["mean"],
            config.normalization["standard_deviation"],
        ))
        self.transform = v2.Compose(operations)

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int):
        row = self.frame.iloc[index]
        with Image.open(row["image_path"]) as image:
            tensor = self.transform(image.convert("RGB"))
        targets = {
            "age": torch.tensor(float(row["age"]), dtype=torch.float32),
            "gender": torch.tensor(int(row["gender"]), dtype=torch.long),
        }
        return tensor, targets, int(index)


def age_group_weights(dataset: RobustUTKFaceDataset) -> torch.Tensor:
    counts = dataset.frame["age_group"].value_counts()
    return torch.tensor(
        [1.0 / float(counts[group]) for group in dataset.frame["age_group"]],
        dtype=torch.double,
    )


def create_robust_loaders(
    config: UTKFaceConfig,
    batch_size: int,
    balanced_age_sampling: bool,
    robust_augmentation: bool,
) -> dict[str, DataLoader]:
    config = replace(config, dataloader={**config.dataloader, "batch_size": batch_size})
    train = RobustUTKFaceDataset(
        config, "train", training=True, robust_augmentation=robust_augmentation
    )
    sampler = (
        WeightedRandomSampler(
            age_group_weights(train), num_samples=len(train), replacement=True
        )
        if balanced_age_sampling else None
    )
    loaders = {
        "train": DataLoader(
            train,
            batch_size=batch_size,
            sampler=sampler,
            shuffle=sampler is None,
            num_workers=int(config.dataloader["num_workers"]),
        ),
        "validation": DataLoader(
            RobustUTKFaceDataset(config, "validation"),
            batch_size=batch_size,
            shuffle=False,
            num_workers=int(config.dataloader["num_workers"]),
        ),
        "test": DataLoader(
            RobustUTKFaceDataset(config, "test"),
            batch_size=batch_size,
            shuffle=False,
            num_workers=int(config.dataloader["num_workers"]),
        ),
        "test_eye_occlusion": DataLoader(
            RobustUTKFaceDataset(config, "test", fixed_eye_occlusion=True),
            batch_size=batch_size,
            shuffle=False,
            num_workers=int(config.dataloader["num_workers"]),
        ),
    }
    return loaders

