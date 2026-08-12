"""Train one isolated Sprint 13 experiment and evaluate its selected model once."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from deepface_analytics.data.utkface import UTKFaceConfig
from deepface_analytics.models.age_gender_robust import RobustAgeGenderModel
from deepface_analytics.training.age_gender_robust import (
    RobustExperimentConfig, build_loaders, classification_metrics, collect,
    fit_temperature, regression_metrics, seed_everything,
    select_uncertainty_threshold, subgroup_metrics, train_stage,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    config = RobustExperimentConfig.from_yaml(args.config)
    seed_everything(config.seed)
    torch.set_num_threads(min(2, torch.get_num_threads()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaders = build_loaders(config)
    model = RobustAgeGenderModel(
        config.architecture, config.task, config.age_mode, config.dropout,
        pretrained=True,
    ).to(device)
    history: list[dict] = []
    best_score, best_epoch, duration = -float("inf"), 0, 0.0
    model.freeze_backbone()
    best_score, best_epoch, elapsed = train_stage(
        model, loaders, config, device, "frozen_head", config.frozen_epochs,
        config.learning_rate, 0, history, best_score, best_epoch,
    )
    duration += elapsed
    model.unfreeze_final_block()
    best_score, best_epoch, elapsed = train_stage(
        model, loaders, config, device, "fine_tune_final_block",
        config.fine_tune_epochs, config.fine_tune_learning_rate,
        config.frozen_epochs, history, best_score, best_epoch,
    )
    duration += elapsed
    best_path = config.checkpoint_directory / f"{config.experiment_name}_best.pt"
    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"], strict=True)

    validation_targets, validation_outputs, _ = collect(
        model, loaders["validation"], config, device
    )
    calibration: dict[str, float] = {}
    if config.task == "gender":
        temperature = fit_temperature(validation_outputs, validation_targets)
        probabilities = (validation_outputs / temperature).softmax(1)
        uncertainty = select_uncertainty_threshold(
            probabilities, validation_targets
        )
        calibration = {
            "temperature": temperature,
            "uncertainty_threshold": uncertainty,
        }
    else:
        temperature = 1.0

    # Test is touched only here, after checkpoint and calibration selection.
    test_targets, test_outputs, _ = collect(model, loaders["test"], config, device)
    dataset = UTKFaceConfig.from_yaml(config.dataset_config)
    full_frame = pd.read_csv(dataset.processed_directory / "samples.csv")
    test_frame = full_frame.loc[full_frame.split == "test"].reset_index(drop=True)
    metrics = (
        classification_metrics(test_targets, test_outputs, temperature)
        if config.task == "gender"
        else regression_metrics(test_targets, test_outputs)
    )
    subgroups = subgroup_metrics(
        test_targets, test_outputs, test_frame, config, temperature
    )
    occ_targets, occ_outputs, _ = collect(
        model, loaders["test_eye_occlusion"], config, device
    )
    occlusion_metrics = (
        classification_metrics(occ_targets, occ_outputs, temperature)
        if config.task == "gender"
        else regression_metrics(occ_targets, occ_outputs)
    )
    result = {
        "experiment": config.experiment_name,
        "config": {key: str(value) if isinstance(value, Path) else value
                   for key, value in config.__dict__.items()},
        "training_duration_seconds": duration,
        "best_validation_epoch": best_epoch,
        "best_validation_metric": best_score if config.task == "gender" else -best_score,
        "calibration": calibration,
        "test_metrics": metrics,
        "test_subgroups": subgroups,
        "synthetic_eye_occlusion_test_metrics": occlusion_metrics,
        "synthetic_occlusion_note": (
            "Auxiliary deterministic robustness view; not a naturally labelled "
            "sunglasses subset and not used for selection."
        ),
        "checkpoint": str(best_path),
    }
    config.metrics_directory.mkdir(parents=True, exist_ok=True)
    (config.metrics_directory / f"{config.experiment_name}_result.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    (config.metrics_directory / f"{config.experiment_name}_history.json").write_text(
        json.dumps({"history": history}, indent=2), encoding="utf-8"
    )
    (config.metrics_directory / f"{config.experiment_name}_calibration.json").write_text(
        json.dumps(calibration, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
