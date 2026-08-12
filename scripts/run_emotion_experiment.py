"""Train and evaluate one FER2013 emotion experiment."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from deepface_analytics.evaluation.emotion import (
    evaluate_test_set,
    plot_training_history,
)
from deepface_analytics.models.emotion import ResNet18Emotion, create_emotion_model
from deepface_analytics.training.emotion import (
    EmotionExperimentConfig,
    build_loaders,
    save_history,
    seed_everything,
    train_stage,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    config = EmotionExperimentConfig.from_yaml(args.config)
    seed_everything(config.seed)
    torch.set_num_threads(min(2, torch.get_num_threads()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}; threads: {torch.get_num_threads()}", flush=True)
    loaders = build_loaders(config)
    model = create_emotion_model(
        config.architecture, config.dropout, pretrained=config.architecture == "resnet18"
    ).to(device)
    last_path = config.checkpoint_directory / f"{config.experiment_name}_last.pt"
    history: list[dict] = []
    best_macro_f1 = -1.0
    best_epoch = 0
    resume_state = None
    if args.resume and last_path.exists():
        resume_state = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(resume_state["model_state"])
        history = resume_state["history"]
        best_macro_f1 = float(resume_state["best_validation_macro_f1"])
        best_epoch = int(
            max(
                history,
                key=lambda record: record["validation"]["macro_f1"],
            )["epoch"]
        )
        print(f"Resuming after epoch {resume_state['epoch']}", flush=True)

    total_duration = 0.0
    if config.architecture != "resnet18":
        completed = len(history)
        remaining = max(0, config.epochs - completed)
        if remaining:
            history, best_macro_f1, best_epoch, duration = train_stage(
                model,
                loaders,
                config,
                device,
                "full",
                remaining,
                config.learning_rate,
                completed,
                history,
                best_macro_f1,
                resume_state,
            )
            total_duration += duration
    else:
        assert isinstance(model, ResNet18Emotion)
        completed_frozen = sum(record["stage"] == "frozen_head" for record in history)
        completed_fine = sum(record["stage"] == "fine_tune_layer4" for record in history)
        if completed_fine == 0:
            model.freeze_backbone()
            remaining = max(0, config.frozen_epochs - completed_frozen)
            if remaining:
                history, best_macro_f1, best_epoch, duration = train_stage(
                    model,
                    loaders,
                    config,
                    device,
                    "frozen_head",
                    remaining,
                    config.learning_rate,
                    completed_frozen,
                    history,
                    best_macro_f1,
                    resume_state,
                )
                total_duration += duration
        model.unfreeze_final_block()
        remaining = max(0, config.fine_tune_epochs - completed_fine)
        if remaining:
            history, best_macro_f1, best_epoch, duration = train_stage(
                model,
                loaders,
                config,
                device,
                "fine_tune_layer4",
                remaining,
                config.fine_tune_learning_rate,
                config.frozen_epochs + completed_fine,
                history,
                best_macro_f1,
                resume_state if completed_fine else None,
            )
            total_duration += duration

    best_path = config.checkpoint_directory / f"{config.experiment_name}_best.pt"
    if not best_path.exists():
        raise RuntimeError("Training produced no best checkpoint")
    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    save_history(config, history, total_duration, best_epoch, best_macro_f1)
    plot_training_history(config, history)
    started = time.perf_counter()
    test_metrics = evaluate_test_set(model, loaders["test"], device, config)
    evaluation_seconds = time.perf_counter() - started
    result = {
        "experiment": config.experiment_name,
        "architecture": config.architecture,
        "best_validation_epoch": best_epoch,
        "best_validation_macro_f1": best_macro_f1,
        "training_duration_seconds": total_duration,
        "evaluation_duration_seconds": evaluation_seconds,
        "test_metrics": {
            key: value
            for key, value in test_metrics.items()
            if key
            in {
                "accuracy",
                "balanced_accuracy",
                "macro_precision",
                "macro_recall",
                "macro_f1",
                "weighted_f1",
            }
        },
    }
    result_path = config.metrics_directory / f"{config.experiment_name}_result.json"
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
