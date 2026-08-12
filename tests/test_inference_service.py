"""Focused tests for final multi-model integration."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import torch
from PIL import Image
from torch import nn

from deepface_analytics.data.preprocessing import DetectedFace
from deepface_analytics.inference_service import (
    MultiModelInferenceService, _construct_model, annotate_image,
    binary_from_logits, build_task_transform, classification_from_logits, constrain_age,
    glasses_from_logits,
)
from scripts.infer_image import build_parser


class FixedDetector:
    def __init__(self, faces: list[DetectedFace]) -> None:
        self.faces = faces

    def detect(self, image: Image.Image,
               minimum_confidence: float) -> list[DetectedFace]:
        return self.faces


class FixedModel(nn.Module):
    def __init__(self, output: list[float]) -> None:
        super().__init__()
        self.register_buffer("output", torch.tensor(output, dtype=torch.float32))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.output.unsqueeze(0).repeat(images.shape[0], 1)


def fixed_models() -> dict[str, nn.Module]:
    return {
        "emotion": FixedModel([0, 0, 0, 3, 0, 0, 0]),
        "age": FixedModel([130]),
        "gender": FixedModel([2, 0]),
        "mask": FixedModel([0, 2]),
        "glasses": FixedModel([0, 2]),
    }


def test_checkpoint_model_construction_outputs() -> None:
    configuration = {"dropout": .3}
    assert _construct_model("emotion", configuration)(
        torch.randn(1, 3, 96, 96)).shape == (1, 7)
    assert _construct_model("age", configuration)(
        torch.randn(1, 3, 96, 96)).shape == (1,)
    for task in ("gender", "mask", "glasses"):
        assert _construct_model(task, configuration)(
            torch.randn(1, 3, 64, 64)).shape == (1, 2)


def test_task_preprocessing_shapes() -> None:
    image = Image.new("RGB", (120, 80), "white")
    base = {
        "input_size": 96, "mean": [.485, .456, .406],
        "std": [.229, .224, .225],
    }
    emotion = build_task_transform({**base, "color_mode": "grayscale_to_rgb"})(image)
    rgb = build_task_transform({**base, "color_mode": "rgb"})(image)
    glasses = build_task_transform(
        {**base, "input_size": 64, "color_mode": "rgb"})(image)
    eye_focused = build_task_transform(
        {**base, "input_size": 64, "color_mode": "rgb",
         "upper_face_fraction": .72})(image)
    assert emotion.shape == rgb.shape == (3, 96, 96)
    assert glasses.shape == (3, 64, 64)
    assert eye_focused.shape == (3, 64, 64)
    restored = emotion * torch.tensor(base["std"]).view(3, 1, 1)
    restored += torch.tensor(base["mean"]).view(3, 1, 1)
    assert torch.allclose(restored[0], restored[1])


def test_probability_threshold_and_age_constraint() -> None:
    prediction = classification_from_logits(
        torch.tensor([[0.0, 2.0]]), ["a", "b"], .6)
    assert prediction.label == "b"
    assert abs(sum(prediction.probabilities.values()) - 1) < 1e-6
    below = glasses_from_logits(
        torch.tensor([[0.0, 1.8]]), ["No Glasses", "Glasses"], .870, .6)
    above = glasses_from_logits(
        torch.tensor([[0.0, 2.0]]), ["No Glasses", "Glasses"], .870, .6)
    assert below.label == "No Glasses"
    assert below.confidence == pytest.approx(below.probabilities["No Glasses"])
    assert above.label == "Glasses"
    assert above.confidence == pytest.approx(above.probabilities["Glasses"])
    assert constrain_age(-2, 0, 116) == 0
    assert constrain_age(130, 0, 116) == 116


def test_eyeglasses_positive_probability_and_complementary_confidence() -> None:
    glasses = binary_from_logits(
        torch.log(torch.tensor([[.10, .90]])),
        ["No Glasses", "Glasses"], .87, .60,
    )
    no_glasses = binary_from_logits(
        torch.log(torch.tensor([[.90, .10]])),
        ["No Glasses", "Glasses"], .87, .60,
    )
    assert glasses.label == "Glasses"
    assert glasses.confidence == pytest.approx(.90)
    assert glasses.debug["predicted_class_index"] == 1
    assert no_glasses.label == "No Glasses"
    assert no_glasses.confidence == pytest.approx(.90)
    assert no_glasses.debug["predicted_class_index"] == 0


def test_mask_mapping_confidence_and_threshold_boundary() -> None:
    classes = ["No Mask", "Mask"]
    mask = binary_from_logits(torch.log(torch.tensor([[.01, .99]])), classes, .5, .6)
    no_mask = binary_from_logits(torch.log(torch.tensor([[.99, .01]])), classes, .5, .6)
    boundary = binary_from_logits(
        torch.log(torch.tensor([[.50, .50]])), classes, .5, .6
    )
    assert (mask.label, mask.confidence) == ("Mask", pytest.approx(.99))
    assert (no_mask.label, no_mask.confidence) == ("No Mask", pytest.approx(.99))
    assert boundary.label == "Mask"
    assert boundary.debug["class_mapping"] == {0: "No Mask", 1: "Mask"}


def test_zero_and_multi_face_structured_output() -> None:
    image = Image.new("RGB", (160, 100), "gray")
    empty = MultiModelInferenceService(
        detector=FixedDetector([]), models=fixed_models())
    assert empty.analyze(image) == []
    crop = Image.new("RGB", (64, 64), "white")
    faces = [
        DetectedFace(crop, (0, 0, 60, 60), .99),
        DetectedFace(crop, (80, 20, 150, 95), .95),
    ]
    service = MultiModelInferenceService(
        detector=FixedDetector(faces), models=fixed_models())
    predictions = service.analyze(image)
    assert len(predictions) == 2
    assert predictions[0].face_number == 1
    assert predictions[1].bounding_box == (80, 20, 150, 95)
    assert predictions[0].estimated_age == 116
    assert predictions[0].glasses.label == "Glasses"


def test_annotation_boundary_safety() -> None:
    image = Image.new("RGB", (100, 80), "black")
    face = DetectedFace(Image.new("RGB", (60, 60)), (-10, -8, 120, 95), .99)
    service = MultiModelInferenceService(
        detector=FixedDetector([face]), models=fixed_models())
    annotated = annotate_image(image, [service.predict_face(face, 1)])
    assert annotated.size == image.size


def test_cli_parser() -> None:
    arguments = build_parser().parse_args([
        "input.jpg", "--output-image", "out.png", "--output-json", "out.json"])
    assert arguments.image == Path("input.jpg")
    assert arguments.output_image == Path("out.png")
    assert arguments.output_json == Path("out.json")


def test_streamlit_module_import() -> None:
    path = Path("app/main.py")
    specification = importlib.util.spec_from_file_location("streamlit_import_test", path)
    module = importlib.util.module_from_spec(specification)
    assert specification.loader is not None
    specification.loader.exec_module(module)
