"""Detect, align, and save faces listed in a source CSV."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from PIL import Image

from deepface_analytics.data.preprocessing import FacePreprocessor


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--source-images", type=Path, required=True)
    parser.add_argument("--output-images", type=Path, default=Path("data/processed/images"))
    parser.add_argument("--output-csv", type=Path, default=Path("data/processed/faces.csv"))
    parser.add_argument("--minimum-confidence", type=float, default=0.9)
    args = parser.parse_args()
    frame = pd.read_csv(args.csv)
    if "image_path" not in frame:
        raise ValueError("The source CSV requires an image_path column")
    preprocessor = FacePreprocessor()
    saved_rows: list[dict] = []

    for _, row in frame.iterrows():
        source_path = args.source_images / str(row["image_path"])
        try:
            with Image.open(source_path) as image:
                faces = preprocessor.detect(image, args.minimum_confidence)
        except (OSError, ValueError) as error:
            print(f"Skipped {source_path}: {error}")
            continue
        if not faces:
            print(f"No face found: {source_path}")
            continue
        face = max(faces, key=lambda item: item.confidence)
        destination_name = f"{source_path.stem}.jpg"
        destination = args.output_images / destination_name
        destination.parent.mkdir(parents=True, exist_ok=True)
        face.image.save(destination, quality=95)
        output_row = row.to_dict()
        output_row["image_path"] = destination_name
        saved_rows.append(output_row)

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(saved_rows).to_csv(args.output_csv, index=False)
    print(f"Saved {len(saved_rows)} aligned faces to {args.output_images}")


if __name__ == "__main__":
    main()
