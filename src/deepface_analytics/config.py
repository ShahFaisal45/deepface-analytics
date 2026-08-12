from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DFA_", env_file=".env", extra="ignore")

    environment: str = "development"
    device: str = "auto"
    model_artifact: Path = Path("models/exported/model.pt")
    model_metadata: Path = Path("models/exported/model.json")
    max_upload_mb: int = Field(default=10, ge=1, le=100)
    store_uploads: bool = False
    log_level: str = "INFO"


class ModelConfig(BaseModel):
    backbone: Literal["custom", "resnet18", "resnet50", "efficientnet_v2_s"] = "resnet18"
    pretrained: bool = True
    input_size: int = Field(default=224, ge=96, le=512)
    dropout: float = Field(default=0.25, ge=0, lt=1)
    adapter_dim: int = Field(default=256, ge=32)
    emotion_classes: int = 7
    age_bins: int = 101
    gender_classes: int = 2
    mask_classes: int = 2
    eyeglasses_classes: int = 2


class TrainingConfig(BaseModel):
    seed: int = 42
    epochs: int = Field(default=30, ge=1)
    batch_size: int = Field(default=32, ge=1)
    learning_rate: float = Field(default=3e-4, gt=0)
    weight_decay: float = Field(default=1e-4, ge=0)
    num_workers: int = Field(default=4, ge=0)
    patience: int = Field(default=7, ge=1)
    task_weights: dict[str, float] = {
        "emotion": 1.0,
        "age": 1.0,
        "gender": 1.0,
        "mask": 1.0,
        "eyeglasses": 1.0,
    }


class ExperimentConfig(BaseModel):
    model: ModelConfig
    training: TrainingConfig
    train_manifest: Path
    validation_manifest: Path
    output_dir: Path = Path("outputs/experiment")


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    return ExperimentConfig.model_validate(payload)

