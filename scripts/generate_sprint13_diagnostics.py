"""Generate post-selection Sprint 13 confusion matrices and error examples."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import torch
from PIL import Image
from sklearn.metrics import confusion_matrix

from deepface_analytics.data.utkface import UTKFaceConfig
from deepface_analytics.models.age_gender_robust import RobustAgeGenderModel
from deepface_analytics.training.age_gender_robust import (
    RobustExperimentConfig, build_loaders, collect,
)

CONFIGS = [
    Path("configs/age_gender_sprint13/age_resnet18_direct.yaml"),
    Path("configs/age_gender_sprint13/age_resnet18_ordinal.yaml"),
    Path("configs/age_gender_sprint13/age_efficientnet_b0_ordinal.yaml"),
    Path("configs/age_gender_sprint13/gender_resnet18.yaml"),
    Path("configs/age_gender_sprint13/gender_efficientnet_b0.yaml"),
]


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(min(2, torch.get_num_threads()))
    figures = Path("reports/figures/age_gender_sprint13")
    metrics = Path("reports/metrics/age_gender_sprint13")
    figures.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv("data/processed/utkface/samples.csv")
    test = frame.loc[frame.split == "test"].reset_index(drop=True)
    for config_path in CONFIGS:
        config = RobustExperimentConfig.from_yaml(config_path)
        model = RobustAgeGenderModel(
            config.architecture, config.task, config.age_mode,
            config.dropout, pretrained=False,
        ).to(device)
        checkpoint = torch.load(
            config.checkpoint_directory / f"{config.experiment_name}_best.pt",
            map_location=device, weights_only=False,
        )
        model.load_state_dict(checkpoint["model_state"], strict=True)
        targets, outputs, _ = collect(model, build_loaders(config)["test"], config, device)
        if config.task == "gender":
            predicted = outputs.argmax(1).numpy()
            matrix = confusion_matrix(targets.numpy(), predicted)
            figure, axis = plt.subplots(figsize=(5, 4))
            sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues",
                        xticklabels=["male label 0", "female label 1"],
                        yticklabels=["male label 0", "female label 1"], ax=axis)
            axis.set_xlabel("Predicted"); axis.set_ylabel("True")
            figure.tight_layout()
            figure.savefig(figures / f"{config.experiment_name}_confusion_matrix.png",
                           dpi=180)
            plt.close(figure)
            errors = test.loc[predicted != targets.numpy()].copy()
            errors["true_gender"] = targets.numpy()[predicted != targets.numpy()]
            errors["predicted_gender"] = predicted[predicted != targets.numpy()]
        else:
            errors = test.copy()
            errors["true_age"] = targets.numpy()
            errors["predicted_age"] = outputs.numpy()
            errors["absolute_error"] = (
                errors["predicted_age"] - errors["true_age"]
            ).abs()
            errors = errors.sort_values("absolute_error", ascending=False)
        errors.head(100).to_csv(
            metrics / f"{config.experiment_name}_error_examples.csv", index=False
        )
        sample = errors.head(12)
        figure, axes = plt.subplots(3, 4, figsize=(10, 8))
        for axis, (_, row) in zip(axes.flat, sample.iterrows(), strict=False):
            with Image.open(row.image_path) as image:
                axis.imshow(image.convert("RGB"))
            if config.task == "gender":
                axis.set_title(
                    f"true {int(row.true_gender)} → pred {int(row.predicted_gender)}",
                    fontsize=9,
                )
            else:
                axis.set_title(
                    f"age {row.true_age:.0f} → {row.predicted_age:.1f}",
                    fontsize=9,
                )
            axis.axis("off")
        figure.tight_layout()
        figure.savefig(figures / f"{config.experiment_name}_error_examples.png",
                       dpi=180)
        plt.close(figure)
        print(f"Generated diagnostics for {config.experiment_name}", flush=True)


if __name__ == "__main__":
    main()
