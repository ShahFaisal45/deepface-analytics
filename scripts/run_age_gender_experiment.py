"""Train and evaluate one UTKFace age or gender experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from deepface_analytics.evaluation.age_gender import evaluate, plot_history
from deepface_analytics.models.age_gender import (
    ResNet18AgeGender,
    create_age_gender_model,
)
from deepface_analytics.training.age_gender import (
    AgeGenderExperimentConfig,
    build_experiment_loaders,
    save_history,
    seed_everything,
    train_stage,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = AgeGenderExperimentConfig.from_yaml(args.config)
    seed_everything(config.seed)
    torch.set_num_threads(min(2, torch.get_num_threads()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaders = build_experiment_loaders(config)
    model = create_age_gender_model(
        config.architecture,
        config.task,
        config.dropout,
        pretrained=config.architecture == "resnet18",
    ).to(device)
    history = []
    best_score = -float("inf")
    best_epoch = 0
    duration = 0.0
    if config.architecture == "baseline":
        history, best_score, best_epoch, duration = train_stage(
            model,
            loaders,
            config,
            device,
            "full",
            config.epochs,
            config.learning_rate,
            0,
            history,
            best_score,
        )
    else:
        assert isinstance(model, ResNet18AgeGender)
        model.freeze_backbone()
        history, best_score, best_epoch, stage_duration = train_stage(
            model,
            loaders,
            config,
            device,
            "frozen_head",
            config.frozen_epochs,
            config.learning_rate,
            0,
            history,
            best_score,
        )
        duration += stage_duration
        model.unfreeze_layer4()
        history, best_score, fine_best_epoch, stage_duration = train_stage(
            model,
            loaders,
            config,
            device,
            "fine_tune_layer4",
            config.fine_tune_epochs,
            config.fine_tune_learning_rate,
            config.frozen_epochs,
            history,
            best_score,
        )
        if fine_best_epoch:
            best_epoch = fine_best_epoch
        duration += stage_duration
    best_path = config.checkpoint_directory / f"{config.experiment_name}_best.pt"
    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    save_history(config, history, duration, best_epoch, best_score)
    plot_history(config, history)
    test_metrics = evaluate(model, loaders["test"], config, device)
    result = {
        "experiment": config.experiment_name,
        "task": config.task,
        "architecture": config.architecture,
        "training_duration_seconds": duration,
        "best_validation_epoch": best_epoch,
        "best_validation_metric": best_score if config.task == "gender" else -best_score,
        "test_metrics": test_metrics,
    }
    config.metrics_directory.mkdir(parents=True, exist_ok=True)
    (
        config.metrics_directory / f"{config.experiment_name}_result.json"
    ).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
