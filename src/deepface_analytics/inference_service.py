"""Reusable five-model, multi-face inference service."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

import torch
import yaml
from PIL import Image, ImageDraw, ImageFont
from torch import nn
from torchvision.transforms import v2

from deepface_analytics.data.preprocessing import DetectedFace, FacePreprocessor
from deepface_analytics.models.age_gender import ResNet18AgeGender
from deepface_analytics.models.emotion import ResNet18Emotion
from deepface_analytics.models.glasses import create_glasses_model
from deepface_analytics.models.mask import ResNet18Mask


class FaceDetector(Protocol):
    def detect(self, image: Image.Image, minimum_confidence: float) -> list[DetectedFace]: ...


@dataclass(frozen=True)
class ClassificationPrediction:
    label: str
    confidence: float
    uncertain: bool
    probabilities: dict[str, float]
    debug: dict[str, Any]


@dataclass(frozen=True)
class FacePrediction:
    face_number: int
    bounding_box: tuple[int, int, int, int]
    detection_confidence: float
    emotion: ClassificationPrediction
    estimated_age: float
    gender_class: ClassificationPrediction
    mask: ClassificationPrediction
    glasses: ClassificationPrediction

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def classification_from_logits(logits: torch.Tensor, classes: list[str],
                               warning_threshold: float) -> ClassificationPrediction:
    raw_logits = logits[0].detach().cpu()
    probabilities = raw_logits.softmax(dim=0)
    index = int(probabilities.argmax())
    confidence = float(probabilities[index])
    return ClassificationPrediction(
        classes[index], confidence, confidence < warning_threshold,
        {name: float(probabilities[position]) for position, name in enumerate(classes)},
        {
            "raw_logits": raw_logits.tolist(),
            "softmax_probabilities": probabilities.tolist(),
            "predicted_class_index": index,
            "class_mapping": {position: name for position, name in enumerate(classes)},
            "decision_rule": "argmax(softmax(logits))",
            "selected_threshold": None,
            "final_displayed_label": classes[index],
            "final_displayed_confidence": confidence,
        },
    )


def binary_from_logits(logits: torch.Tensor, classes: list[str], threshold: float,
                       warning_threshold: float) -> ClassificationPrediction:
    """Interpret class-1 probability with an explicit validation threshold."""
    if len(classes) != 2:
        raise ValueError("Binary inference requires exactly two class names")
    raw_logits = logits[0].detach().cpu()
    probabilities = raw_logits.softmax(dim=0)
    positive = float(probabilities[1])
    index = int(positive >= threshold)
    confidence = positive if index == 1 else 1.0 - positive
    return ClassificationPrediction(
        classes[index], confidence, confidence < warning_threshold,
        {classes[0]: float(probabilities[0]), classes[1]: positive},
        {
            "raw_logits": raw_logits.tolist(),
            "softmax_probabilities": probabilities.tolist(),
            "positive_class_probability": positive,
            "predicted_class_index": index,
            "class_mapping": {0: classes[0], 1: classes[1]},
            "positive_class": classes[1],
            "decision_rule": f"P({classes[1]}) >= {threshold}",
            "selected_threshold": threshold,
            "final_displayed_label": classes[index],
            "final_displayed_confidence": confidence,
        },
    )


def glasses_from_logits(
    logits: torch.Tensor,
    classes: list[str],
    threshold: float,
    warning_threshold: float,
) -> ClassificationPrediction:
    """Predict eyeglasses using the class with the highest probability."""

    if len(classes) != 2:
        raise ValueError("Eyeglasses inference requires exactly two class names")

    raw_logits = logits[0].detach().cpu()
    probabilities = raw_logits.softmax(dim=0)

    # Select the class with the highest probability
    index = int(probabilities.argmax())
    confidence = float(probabilities[index])

    return ClassificationPrediction(
        label=classes[index],
        confidence=confidence,
        uncertain=confidence < warning_threshold,
        probabilities={
            classes[0]: float(probabilities[0]),
            classes[1]: float(probabilities[1]),
        },
        debug={
            "raw_logits": raw_logits.tolist(),
            "softmax_probabilities": probabilities.tolist(),
            "predicted_class_index": index,
            "class_mapping": {
                0: classes[0],
                1: classes[1],
            },
            "decision_rule": "argmax(softmax(logits))",
            "selected_threshold": None,
            "final_displayed_label": classes[index],
            "final_displayed_confidence": confidence,
        },
    )

def constrain_age(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(maximum, value))


def build_task_transform(task: dict[str, Any]) -> v2.Compose:
    operations: list[Any] = [v2.ToImage()]
    if task["color_mode"] == "grayscale_to_rgb":
        operations.append(v2.Grayscale(num_output_channels=3))
    upper_fraction = float(task.get("upper_face_fraction", 1.0))
    if upper_fraction < 1.0:
        operations.append(v2.Lambda(
            lambda image: v2.functional.crop(
                image, 0, 0,
                max(1, round(v2.functional.get_dimensions(image)[1] * upper_fraction)),
                v2.functional.get_dimensions(image)[2],
            )
        ))
    operations.extend([
        v2.Resize((int(task["input_size"]), int(task["input_size"])), antialias=True),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(task["mean"], task["std"]),
    ])
    return v2.Compose(operations)


def _construct_model(task_name: str, task: dict[str, Any]) -> nn.Module:
    dropout = float(task["dropout"])
    if task_name == "emotion":
        return ResNet18Emotion(dropout, pretrained=False)
    if task_name in {"age", "gender"}:
        return ResNet18AgeGender(task_name, dropout, pretrained=False)
    if task_name == "mask":
        return ResNet18Mask(dropout, pretrained=False)
    if task_name == "glasses":
        return create_glasses_model(
            str(task.get("architecture", "resnet18")), dropout, pretrained=False
        )
    raise ValueError(f"Unsupported inference task: {task_name}")


class MultiModelInferenceService:
    """Load once, then detect and analyze every valid face in an image."""

    def __init__(self, config_path: str | Path = "configs/inference.yaml",
                 detector: FaceDetector | None = None,
                 models: dict[str, nn.Module] | None = None) -> None:
        self.config_path = Path(config_path)
        self.config = yaml.safe_load(self.config_path.read_text(encoding="utf-8"))
        requested = self.config["device"]
        self.device = torch.device(
            "cuda" if requested == "auto" and torch.cuda.is_available()
            else "cpu" if requested == "auto" else requested
        )
        detector_config = self.config["face_detector"]
        self.detector = detector or FacePreprocessor(
            image_size=int(detector_config["aligned_crop_size"]),
            margin=int(detector_config["margin"]), device=str(self.device),
        )
        self.models = models or self._load_models()
        self.transforms = {
            name: build_task_transform(task)
            for name, task in self.config["tasks"].items()
        }

    def _load_models(self) -> dict[str, nn.Module]:
        loaded: dict[str, nn.Module] = {}
        missing = [
            str(task["checkpoint"]) for task in self.config["tasks"].values()
            if not Path(task["checkpoint"]).is_file()
        ]
        if missing:
            raise FileNotFoundError("Missing selected checkpoints: " + ", ".join(missing))
        for name, task in self.config["tasks"].items():
            model = _construct_model(name, task).to(self.device)
            checkpoint = torch.load(
                task["checkpoint"], map_location=self.device, weights_only=False
            )
            if "model_state" not in checkpoint:
                raise ValueError(f"{name} checkpoint has no model_state")
            try:
                model.load_state_dict(checkpoint["model_state"], strict=True)
            except RuntimeError as error:
                raise ValueError(f"Incompatible {name} checkpoint: {error}") from error
            model.eval()
            loaded[name] = model
        return loaded

    def analyze(self, image: Image.Image) -> list[FacePrediction]:
        rgb = image.convert("RGB")
        detector_config = self.config["face_detector"]
        detected = self.detector.detect(
            rgb, minimum_confidence=float(detector_config["minimum_confidence"])
        )
        minimum = int(detector_config["minimum_face_size"])
        valid = [
            face for face in detected
            if face.box[2] - face.box[0] >= minimum
            and face.box[3] - face.box[1] >= minimum
        ]
        return [
            self.predict_face(face, index + 1) for index, face in enumerate(valid)
        ]

    def predict_face(self, face: DetectedFace, number: int) -> FacePrediction:
        tensors = {
            name: transform(face.image).unsqueeze(0).to(self.device)
            for name, transform in self.transforms.items()
        }
        with torch.inference_mode():
            outputs = {
                name: self.models[name](tensors[name]) for name in self.models
            }
        warning = float(self.config["confidence_warning_threshold"])
        tasks = self.config["tasks"]
        age = constrain_age(
            float(outputs["age"].reshape(-1)[0]),
            float(tasks["age"]["minimum"]), float(tasks["age"]["maximum"]),
        )
        return FacePrediction(
            number, face.box, face.confidence,
            classification_from_logits(outputs["emotion"], tasks["emotion"]["classes"],
                                       warning),
            age,
            classification_from_logits(outputs["gender"], tasks["gender"]["classes"],
                                       warning),
            binary_from_logits(
                outputs["mask"], tasks["mask"]["classes"],
                float(tasks["mask"].get("positive_threshold", 0.5)), warning,
            ),
            glasses_from_logits(
                outputs["glasses"], tasks["glasses"]["classes"],
                float(tasks["glasses"]["positive_threshold"]), warning,
            ),
        )

    def checkpoint_paths(self) -> dict[str, str]:
        return {
            name: str(task["checkpoint"])
            for name, task in self.config["tasks"].items()
        }


def annotate_image(image: Image.Image, predictions: list[FacePrediction]) -> Image.Image:
    annotated = image.convert("RGB").copy()
    draw = ImageDraw.Draw(annotated)
    width, height = annotated.size
    font = ImageFont.load_default()
    for prediction in predictions:
        left, top, right, bottom = prediction.bounding_box
        left, top = max(0, min(width - 1, left)), max(0, min(height - 1, top))
        right, bottom = max(left + 1, min(width, right)), max(top + 1, min(height, bottom))
        draw.rectangle((left, top, right - 1, bottom - 1), outline="#00E5FF", width=3)
        text = (
            f"F{prediction.face_number} {prediction.emotion.label} "
            f"~{prediction.estimated_age:.0f}y"
        )
        box = draw.textbbox((0, 0), text, font=font)
        text_width, text_height = box[2] - box[0], box[3] - box[1]
        label_left = min(left, max(0, width - text_width - 6))
        label_top = top - text_height - 7 if top >= text_height + 7 else min(
            height - text_height - 7, bottom + 2
        )
        label_top = max(0, label_top)
        draw.rectangle(
            (label_left, label_top, min(width, label_left + text_width + 6),
             min(height, label_top + text_height + 6)),
            fill="#003B46",
        )
        draw.text((label_left + 3, label_top + 3), text, fill="white", font=font)
    return annotated
