import torch

from deepface_analytics.models import CustomMultiTaskCNN, create_model


def test_custom_model_output_shapes() -> None:
    model = CustomMultiTaskCNN(age_bins=101)
    outputs = model(torch.randn(2, 3, 96, 96))
    assert outputs["emotion"].shape == (2, 7)
    assert outputs["age"].shape == (2, 101)
    assert outputs["gender"].shape == (2, 2)
    assert outputs["mask"].shape == (2, 2)
    assert outputs["eyeglasses"].shape == (2, 2)


def test_model_factory_returns_custom_model() -> None:
    assert isinstance(create_model("custom_cnn", pretrained=False), CustomMultiTaskCNN)

