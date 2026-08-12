"""Model loading and prediction used by the Streamlit application."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from PIL import Image

from deepface_analytics.data.csv_dataset import EMOTIONS
from deepface_analytics.data.transforms import build_transforms
from deepface_analytics.models import create_model


class FaceAttributePredictor:
    def __init__(
        self,
        checkpoint: str | Path,
        architecture: str = "resnet18",
        image_size: int = 224,
        age_bins: int = 101,
    ) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = create_model(architecture, False, age_bins).to(self.device)
        state = torch.load(checkpoint, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state)
        self.model.eval()
        self.transform = build_transforms(image_size, False)

    def predict(self, face: Image.Image) -> dict[str, Any]:
        image = self.transform(face.convert("RGB")).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            output = self.model(image)
        probabilities = {task: logits.softmax(dim=1)[0] for task, logits in output.items()}
        age_values = torch.arange(probabilities["age"].shape[0], device=self.device)
        return {
            "emotion": EMOTIONS[int(probabilities["emotion"].argmax())],
            "emotion_confidence": float(probabilities["emotion"].max()),
            "age": float(probabilities["age"] @ age_values.float()),
            "gender": ["female", "male"][int(probabilities["gender"].argmax())],
            "gender_confidence": float(probabilities["gender"].max()),
            "mask": ["no mask", "mask"][int(probabilities["mask"].argmax())],
            "mask_confidence": float(probabilities["mask"].max()),
            "eyeglasses": ["no eyeglasses", "eyeglasses"][
                int(probabilities["eyeglasses"].argmax())
            ],
            "eyeglasses_confidence": float(probabilities["eyeglasses"].max()),
        }

