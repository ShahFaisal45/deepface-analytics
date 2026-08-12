"""Validate, prepare, and analyze CelebA for Eyeglasses only."""

from deepface_analytics.data.celeba_glasses import (
    CelebAGlassesConfig, prepare_celeba_glasses,
)
from deepface_analytics.data.celeba_glasses_eda import generate_eda


def main() -> None:
    config = CelebAGlassesConfig.from_yaml("configs/celeba_glasses.yaml")
    frame, statistics = prepare_celeba_glasses(config)
    artifacts = generate_eda(config, frame, statistics)
    print(f"Prepared {len(frame):,} complete official-split samples")
    print(statistics)
    print("Artifacts:", *artifacts, sep="\n")


if __name__ == "__main__":
    main()

