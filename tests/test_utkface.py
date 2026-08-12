from __future__ import annotations

import zipfile
from pathlib import Path

import pytest
import torch

from deepface_analytics.data.utkface import parse_filename, validate_archive
from deepface_analytics.models.age_gender import (
    BaselineAgeGenderCNN,
    ResNet18AgeGender,
)


def test_official_utkface_filename_parsing() -> None:
    assert parse_filename("25_0_2_20170101010101000.jpg.chip.jpg") == (25, 0)
    assert parse_filename("91_1_0_20170101010101000.jpg") == (91, 1)
    with pytest.raises(ValueError):
        parse_filename("invalid.jpg")


def test_utkface_archive_rejects_unsafe_paths(tmp_path: Path) -> None:
    path = tmp_path / "UTKFace.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("../bad.jpg", b"bad")
    with pytest.raises(ValueError, match="Unsafe"):
        validate_archive(path)


def test_age_gender_model_output_shapes() -> None:
    images = torch.randn(2, 3, 64, 64)
    assert BaselineAgeGenderCNN("gender")(images).shape == (2, 2)
    ages = BaselineAgeGenderCNN("age")(images)
    assert ages.shape == (2,)
    assert torch.all((ages >= 0) & (ages <= 116))
    resnet = ResNet18AgeGender("gender", pretrained=False)
    assert resnet(torch.randn(2, 3, 96, 96)).shape == (2, 2)
