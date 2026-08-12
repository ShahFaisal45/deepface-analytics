import pandas as pd
import torch

from deepface_analytics.data.utkface_robust import (
    AGE_GROUP_LABELS, RandomEyeOcclusion, add_age_groups,
)
from deepface_analytics.models.age_gender_robust import (
    RobustAgeGenderModel, ordinal_targets,
)


def test_age_group_boundaries():
    frame = add_age_groups(pd.DataFrame({"age": [0, 5, 6, 12, 13, 19, 20, 39, 40, 59, 60, 116]}))
    assert frame.age_group.tolist() == [
        "0-5", "0-5", "6-12", "6-12", "13-19", "13-19",
        "20-39", "20-39", "40-59", "40-59", "60+", "60+",
    ]
    assert len(AGE_GROUP_LABELS) == 6


def test_eye_occlusion_preserves_shape():
    image = torch.ones(3, 128, 128)
    transformed = RandomEyeOcclusion(1.0)(image)
    assert transformed.shape == image.shape
    assert not torch.equal(transformed, image)


def test_ordinal_targets_and_expected_age():
    ages = torch.tensor([0.0, 6.0, 116.0])
    target = ordinal_targets(ages)
    assert target.shape == (3, 116)
    assert target.sum(1).tolist() == [0.0, 6.0, 116.0]


def test_robust_model_output_shapes():
    gender = RobustAgeGenderModel("resnet18", "gender", pretrained=False)
    ordinal = RobustAgeGenderModel("resnet18", "age", "ordinal", pretrained=False)
    images = torch.randn(2, 3, 64, 64)
    assert gender(images).shape == (2, 2)
    output = ordinal(images)
    assert output.shape == (2, 116)
    assert ordinal.decode_age(output).shape == (2,)
