"""Face detection, alignment, and dataset preprocessing helpers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image


@dataclass
class DetectedFace:
    image: Image.Image
    box: tuple[int, int, int, int]
    confidence: float


class FacePreprocessor:
    """Detect and align faces using MTCNN when the optional dependency is installed."""

    def __init__(self, image_size: int = 224, margin: int = 24, device: str = "cpu") -> None:
        try:
            from facenet_pytorch import MTCNN
        except ImportError as exc:
            raise ImportError(
                "Face preprocessing requires the optional 'vision' dependencies."
            ) from exc
        self.detector = MTCNN(
            image_size=image_size,
            margin=margin,
            keep_all=True,
            post_process=False,
            device=device,
        )

    def detect(self, image: Image.Image, minimum_confidence: float = 0.9) -> list[DetectedFace]:
        rgb = image.convert("RGB")
        boxes, probabilities, landmarks = self.detector.detect(rgb, landmarks=True)
        if boxes is None or probabilities is None or landmarks is None:
            return []
        faces: list[DetectedFace] = []
        array = np.asarray(rgb)
        height, width = array.shape[:2]
        for box, probability, face_landmarks in zip(
            boxes, probabilities, landmarks, strict=True
        ):
            if probability is None or probability < minimum_confidence:
                continue
            numeric_box = np.asarray(box, dtype=np.float64)
            numeric_landmarks = np.asarray(face_landmarks, dtype=np.float32)
            if numeric_box.shape != (4,) or numeric_landmarks.shape != (5, 2):
                continue
            if not np.isfinite(numeric_box).all() or not np.isfinite(
                numeric_landmarks
            ).all():
                continue
            left, top, right, bottom = np.rint(numeric_box).astype(int)
            left, top = max(0, left), max(0, top)
            right, bottom = min(width, right), min(height, bottom)
            if right <= left or bottom <= top:
                continue
            crop = self._align(array, numeric_landmarks)
            faces.append(
                DetectedFace(
                    crop,
                    (int(left), int(top), int(right), int(bottom)),
                    float(probability),
                )
            )
        return faces

    def _align(self, image: np.ndarray, landmarks: np.ndarray) -> Image.Image:
        """Align both eyes and the nose to stable canonical positions."""
        try:
            import cv2
        except ImportError as exc:
            raise ImportError("Alignment requires opencv-python-headless.") from exc
        output_size = self.detector.image_size
        source = np.float32([landmarks[0], landmarks[1], landmarks[2]])
        destination = np.float32(
            [
                [0.32 * output_size, 0.38 * output_size],
                [0.68 * output_size, 0.38 * output_size],
                [0.50 * output_size, 0.58 * output_size],
            ]
        )
        transformation = cv2.getAffineTransform(source, destination)
        aligned = cv2.warpAffine(
            image,
            transformation,
            (output_size, output_size),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        return Image.fromarray(aligned)
