"""Prepare, validate, and analyse FER2013 without training a model."""

from __future__ import annotations

import argparse
from pathlib import Path

from deepface_analytics.data.fer2013 import (
    FER2013Config,
    create_fer2013_dataloaders,
    dataset_statistics,
    inspect_archive,
    prepare_dataset,
    save_processed_dataset,
    write_statistics,
)
from deepface_analytics.data.fer2013_eda import generate_eda


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/fer2013.yaml"))
    args = parser.parse_args()
    config = FER2013Config.from_yaml(args.config)

    archive_information = inspect_archive(config.archive_path)
    prepared = prepare_dataset(config)
    save_processed_dataset(prepared, config.processed_directory)
    statistics = dataset_statistics(prepared)
    write_statistics(statistics, config.processed_directory)
    artifacts = generate_eda(prepared, statistics, config, archive_information)

    loaders = create_fer2013_dataloaders(config)
    for split, loader in loaders.items():
        images, labels = next(iter(loader))
        expected = len(loader.dataset)
        print(
            f"{split}: {expected} samples; first batch "
            f"{tuple(images.shape)}, labels {tuple(labels.shape)}"
        )
    print(f"Valid samples: {statistics['valid_samples']}")
    print(f"Invalid samples: {statistics['invalid_samples']}")
    print(
        "Excluded cross-split duplicate occurrences: "
        f"{statistics['excluded_cross_split_duplicates']}"
    )
    print(f"Artifacts written: {len(artifacts)}")


if __name__ == "__main__":
    main()
