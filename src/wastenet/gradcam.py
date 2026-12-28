"""Grad-CAM on the last convolutional block."""

from __future__ import annotations

import torch
from torch import nn


def grad_cam(model: nn.Module, x: torch.Tensor, class_index: int | None = None) -> torch.Tensor:
    """Return an (H, W) heatmap in [0, 1] for one image batch of size 1.

    Gradients of the class score are averaged per channel of `layer4`, used to weight that
    channel's activations, summed, and passed through ReLU (Selvaraju et al., 2017).
    """
    stored: dict[str, torch.Tensor] = {}

    def keep(_module, _inputs, output):
        output.retain_grad()
        stored["features"] = output

    hook = model.layer4.register_forward_hook(keep)
    try:
        model.eval()
        with torch.enable_grad():
            logits = model(x.requires_grad_(True))
            index = int(logits.argmax(1)) if class_index is None else class_index
            model.zero_grad(set_to_none=True)
            logits[0, index].backward()
        features = stored["features"]
        weights = features.grad.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * features).sum(1))[0].detach()
    finally:
        hook.remove()
    peak = cam.max()
    return cam / peak if peak > 0 else cam
