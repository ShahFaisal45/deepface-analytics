"""Train, validation-select, and once-only test a glasses experiment."""

from __future__ import annotations

import argparse
import json
import time

import torch

from deepface_analytics.evaluation.glasses import (
    create_figures, generate_gradcam, metrics_at, predict, save_json,
)
from deepface_analytics.models.glasses import ResNet18Glasses, create_glasses_model
from deepface_analytics.training.glasses import (
    GlassesExperimentConfig, experiment_loaders, save_history, seed_everything,
    train_stage,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()
    config = GlassesExperimentConfig.from_yaml(args.config)
    seed_everything(config.seed)
    torch.set_num_threads(min(2, torch.get_num_threads()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaders = experiment_loaders(config)
    model = create_glasses_model(
        config.architecture, config.dropout, not args.no_pretrained
    ).to(device)
    history, best_score, best_epoch, duration = [], -1.0, 0, 0.0
    last_path = config.checkpoint_directory / f"{config.experiment_name}_last.pt"
    if args.resume and last_path.is_file():
        state = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model_state"])
        history = state.get("history", [])
        best_score = float(state.get("score", -1))
        print(f"Resumed model and history at epoch {state['epoch']}")
    started = time.perf_counter()
    if config.architecture == "baseline":
        remaining = max(0, config.epochs - len(history))
        if remaining:
            best_score, best_epoch, elapsed = train_stage(
                model, loaders, config, device, "full_network", remaining,
                config.learning_rate, len(history), history, best_score)
            duration += elapsed
    else:
        assert isinstance(model, ResNet18Glasses)
        frozen_done = sum(row["stage"] == "frozen_backbone" for row in history)
        if frozen_done < config.frozen_epochs:
            model.freeze_backbone()
            best_score, best_epoch, elapsed = train_stage(
                model, loaders, config, device, "frozen_backbone",
                config.frozen_epochs - frozen_done, config.learning_rate,
                len(history), history, best_score)
            duration += elapsed
        fine_done = sum(row["stage"] == "layer4_fine_tune" for row in history)
        if fine_done < config.fine_tune_epochs:
            model.unfreeze_layer4()
            best_score, stage_epoch, elapsed = train_stage(
                model, loaders, config, device, "layer4_fine_tune",
                config.fine_tune_epochs - fine_done, config.fine_tune_learning_rate,
                len(history), history, best_score)
            duration += elapsed
            best_epoch = stage_epoch or best_epoch
    best_path = config.checkpoint_directory / f"{config.experiment_name}_best.pt"
    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    best_epoch = int(checkpoint["epoch"])
    save_history(config, history, duration, best_epoch, float(checkpoint["score"]))
    targets, scores, indices = predict(model, loaders["test"], device)
    selected_threshold = float(checkpoint["validation_threshold"])
    metrics = {
        "experiment_name": config.experiment_name,
        "architecture": config.architecture,
        "best_validation_epoch": best_epoch,
        "best_validation_f1_default_threshold": float(checkpoint["score"]),
        "validation_selected_threshold": selected_threshold,
        "validation_f1_at_selected_threshold": float(
            checkpoint["validation_threshold_f1"]),
        "training_duration_seconds": duration,
        "wall_seconds": time.perf_counter() - started,
        "device": str(device),
        "default_threshold_metrics": metrics_at(targets, scores, .5),
        "selected_threshold_metrics": metrics_at(
            targets, scores, selected_threshold),
    }
    save_json(config.metrics_directory / f"{config.experiment_name}_test_metrics.json",
              metrics)
    create_figures(history, targets, scores, indices, loaders["test"].dataset,
                   config.figures_directory, config.experiment_name,
                   selected_threshold)
    gradcam = []
    if config.architecture == "resnet18":
        gradcam = generate_gradcam(model, loaders["test"].dataset, device,
                                   config.figures_directory, config.experiment_name)
    print(json.dumps(metrics, indent=2))
    print("Grad-CAM:", [str(path) for path in gradcam])


if __name__ == "__main__":
    main()

