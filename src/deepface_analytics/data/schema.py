from __future__ import annotations

from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, Field, model_validator


class Split(StrEnum):
    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"
    EXTERNAL_TEST = "external_test"


class Emotion(StrEnum):
    ANGER = "anger"
    DISGUST = "disgust"
    FEAR = "fear"
    HAPPINESS = "happiness"
    SADNESS = "sadness"
    SURPRISE = "surprise"
    NEUTRAL = "neutral"


class SampleRecord(BaseModel):
    sample_id: str = Field(min_length=1)
    source_dataset: str = Field(min_length=1)
    image_path: Path
    split: Split
    identity_id: str | None = None
    duplicate_group_id: str | None = None
    emotion: Emotion | None = None
    age: float | None = Field(default=None, ge=0, le=120)
    gender: int | None = Field(default=None, ge=0, le=1)
    mask: int | None = Field(default=None, ge=0, le=1)
    eyeglasses: int | None = Field(default=None, ge=0, le=1)
    face_box: tuple[float, float, float, float] | None = None
    detector_confidence: float | None = Field(default=None, ge=0, le=1)
    quality_score: float | None = Field(default=None, ge=0, le=1)
    exclusion_reason: str | None = None

    @model_validator(mode="after")
    def require_at_least_one_label(self) -> SampleRecord:
        values = (self.emotion, self.age, self.gender, self.mask, self.eyeglasses)
        if all(value is None for value in values):
            raise ValueError("Every included sample requires at least one task label")
        return self

    def task_validity(self) -> dict[str, bool]:
        return {
            "emotion": self.emotion is not None,
            "age": self.age is not None,
            "gender": self.gender is not None,
            "mask": self.mask is not None,
            "eyeglasses": self.eyeglasses is not None,
        }

