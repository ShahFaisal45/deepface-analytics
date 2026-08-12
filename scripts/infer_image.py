"""Command-line multi-face, five-task inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image

from deepface_analytics.inference_service import (
    MultiModelInferenceService, annotate_image,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run DeepFace Analytics on one image")
    parser.add_argument("image", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/inference.yaml"))
    parser.add_argument("--output-image", type=Path,
                        default=Path("reports/inference/annotated.jpg"))
    parser.add_argument("--output-json", type=Path,
                        default=Path("reports/inference/predictions.json"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.image.is_file():
        raise FileNotFoundError(f"Input image not found: {args.image}")
    image = Image.open(args.image).convert("RGB")
    service = MultiModelInferenceService(args.config)
    predictions = service.analyze(image)
    annotated = annotate_image(image, predictions)
    args.output_image.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    annotated.save(args.output_image)
    args.output_json.write_text(json.dumps({
        "input_image": str(args.image), "device": str(service.device),
        "face_count": len(predictions),
        "predictions": [prediction.to_dict() for prediction in predictions],
    }, indent=2), encoding="utf-8")
    print(f"Detected {len(predictions)} face(s)")
    print(f"Annotated image: {args.output_image}")
    print(f"Predictions JSON: {args.output_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

