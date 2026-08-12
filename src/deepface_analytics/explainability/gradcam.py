"""Task-specific Grad-CAM for the shared multi-task CNN."""

from __future__ import annotations

import torch
from torch import nn


class GradCAM:
    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self.forward_handle = target_layer.register_forward_hook(self._save_activations)
        self.backward_handle = target_layer.register_full_backward_hook(self._save_gradients)

    def _save_activations(
        self, _module: nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor
    ) -> None:
        self.activations = output

    def _save_gradients(
        self,
        _module: nn.Module,
        _gradient_input: tuple[torch.Tensor | None, ...],
        gradient_output: tuple[torch.Tensor | None, ...],
    ) -> None:
        self.gradients = gradient_output[0]

    def generate(
        self, image: torch.Tensor, task: str, class_index: int | None = None
    ) -> torch.Tensor:
        self.model.zero_grad(set_to_none=True)
        outputs = self.model(image)
        logits = outputs[task]
        selected_class = int(logits.argmax(dim=1).item()) if class_index is None else class_index
        logits[:, selected_class].sum().backward()
        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture features")
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        heatmap = torch.relu((weights * self.activations).sum(dim=1, keepdim=True))
        heatmap = nn.functional.interpolate(
            heatmap, size=image.shape[-2:], mode="bilinear", align_corners=False
        )
        heatmap = heatmap.squeeze()
        return (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)

    def close(self) -> None:
        self.forward_handle.remove()
        self.backward_handle.remove()

