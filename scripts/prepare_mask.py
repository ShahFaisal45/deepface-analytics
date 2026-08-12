"""Validate, prepare, and analyze the face-mask dataset."""

from pathlib import Path

from deepface_analytics.data.mask import MaskConfig, prepare_mask_dataset
from deepface_analytics.data.mask_eda import generate_mask_eda


def main() -> None:
    config = MaskConfig.from_yaml(Path("configs/mask.yaml"))
    frame, statistics = prepare_mask_dataset(config)
    artifacts = generate_mask_eda(config, frame, statistics)
    print(f"Prepared {len(frame):,} unique mask samples")
    print(statistics)
    print("Artifacts:")
    for path in artifacts:
        print(path)


if __name__ == "__main__":
    main()

