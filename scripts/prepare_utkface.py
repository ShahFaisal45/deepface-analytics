"""Validate, extract, prepare, and analyse UTKFace."""

from __future__ import annotations

import argparse
from pathlib import Path

from deepface_analytics.data.utkface import (
    UTKFaceConfig,
    create_utkface_loaders,
    prepare_utkface,
)
from deepface_analytics.data.utkface_eda import generate_utkface_eda


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/utkface.yaml"))
    args = parser.parse_args()
    config = UTKFaceConfig.from_yaml(args.config)
    frame, statistics = prepare_utkface(config)
    generate_utkface_eda(frame, statistics, config)
    loaders = create_utkface_loaders(config)
    for split, loader in loaders.items():
        images, targets, _ = next(iter(loader))
        print(
            f"{split}: {len(loader.dataset)} samples, images={tuple(images.shape)}, "
            f"age={tuple(targets['age'].shape)}, gender={tuple(targets['gender'].shape)}"
        )
    print(statistics)


if __name__ == "__main__":
    main()
