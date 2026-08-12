"""Train and evaluate one mask-classification experiment."""

from __future__ import annotations

import argparse
import json
import time

import torch

from deepface_analytics.evaluation.mask import (
    compute_metrics, generate_gradcam, plot_evaluation, plot_history,
    plot_predictions, predict, save_metrics,
)
from deepface_analytics.models.mask import ResNet18Mask, create_mask_model
from deepface_analytics.training.mask import (
    MaskExperimentConfig, build_loaders, save_history, seed_everything, train_stage,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true",
                        help="Testing only; experiments require ImageNet weights")
    args = parser.parse_args()
    config = MaskExperimentConfig.from_yaml(args.config)
    seed_everything(config.seed)
    torch.set_num_threads(min(2, torch.get_num_threads()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device} threads={torch.get_num_threads()}")
    loaders = build_loaders(config)
    model = create_mask_model(
        config.architecture, config.dropout, pretrained=not args.no_pretrained
    ).to(device)
    history: list[dict] = []
    best_score, best_epoch, duration = -1.0, 0, 0.0
    started = time.perf_counter()
    if config.architecture == "baseline":
        history, best_score, best_epoch, elapsed = train_stage(
            model, loaders, config, device, "full_network", config.epochs,
            config.learning_rate, 0, history, best_score, args.resume
        )
        duration += elapsed
    else:
        assert isinstance(model, ResNet18Mask)
        model.freeze_backbone()
        history, best_score, best_epoch, elapsed = train_stage(
            model, loaders, config, device, "frozen_backbone", config.frozen_epochs,
            config.learning_rate, 0, history, best_score, args.resume
        )
        duration += elapsed
        model.unfreeze_layer4()
        history, best_score, fine_best, elapsed = train_stage(
            model, loaders, config, device, "layer4_fine_tune",
            config.fine_tune_epochs, config.fine_tune_learning_rate,
            len(history), history, best_score
        )
        duration += elapsed
        if fine_best:
            best_epoch = fine_best
    save_history(config, history, duration, best_epoch, best_score)
    best_path = config.checkpoint_directory / f"{config.experiment_name}_best.pt"
    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    targets, predictions, scores, indices = predict(model, loaders["test"], device)
    metrics = compute_metrics(targets, predictions, scores)
    metrics.update({
        "experiment_name": config.experiment_name,
        "architecture": config.architecture, "best_validation_f1": best_score,
        "best_validation_epoch": int(checkpoint["epoch"]),
        "training_duration_seconds": duration,
        "total_wall_seconds": time.perf_counter() - started,
        "device": str(device),
    })
    save_metrics(config.metrics_directory / f"{config.experiment_name}_test_metrics.json",
                 metrics)
    plot_history(history, config.figures_directory, config.experiment_name)
    plot_evaluation(metrics, targets, scores, config.figures_directory,
                    config.experiment_name)
    plot_predictions(loaders["test"].dataset, targets, predictions, scores, indices,
                     config.figures_directory, config.experiment_name)
    gradcam = []
    if config.architecture == "resnet18":
        gradcam = generate_gradcam(model, loaders["test"].dataset, device,
                                   config.figures_directory, config.experiment_name)
    print(json.dumps(metrics, indent=2))
    print("Grad-CAM:", [str(path) for path in gradcam])


if __name__ == "__main__":
    main()

