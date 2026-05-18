"""Grad-CAM for the trained model.

Generates heatmaps overlaid on input X-rays so the paper can audit whether
the model attends to lung fields or to shortcut features (markers, text
overlays, image corners).

Usage:
    from src.gradcam import GradCAM, overlay_heatmap
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


class GradCAM:
    """Standard Grad-CAM (Selvaraju et al. 2017) for a single target layer.

    Works on any model where you can identify the last conv block as a
    submodule. For DenseNet121 wrapped by _SingleLogitWrapper, that is
    `model.model.features` (the final dense block sits inside).
    """

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self._fwd_handle = target_layer.register_forward_hook(self._save_activation)
        self._bwd_handle = target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, _module, _input, output):
        self.activations = output.detach()

    def _save_gradient(self, _module, _grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def __call__(self, x: torch.Tensor) -> np.ndarray:
        """Returns a (H, W) heatmap in [0, 1] for a single input image (batch=1)."""
        self.model.eval()
        self.model.zero_grad()
        logit = self.model(x)
        # For binary classification with a single logit, backprop the logit itself.
        score = logit.sum()
        score.backward()

        assert self.activations is not None and self.gradients is not None
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # GAP over spatial dims
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam[0, 0].cpu().numpy()
        cam -= cam.min()
        if cam.max() > 0:
            cam /= cam.max()
        return cam

    def close(self):
        self._fwd_handle.remove()
        self._bwd_handle.remove()


def overlay_heatmap(image_pil: Image.Image, cam: np.ndarray, alpha: float = 0.4) -> Image.Image:
    """Overlay a normalized heatmap on a PIL image. Returns an RGB PIL image."""
    import matplotlib.cm as mpl_cm

    image_rgb = np.array(image_pil.convert("RGB"), dtype=np.float32) / 255.0
    heatmap = mpl_cm.get_cmap("jet")(cam)[..., :3]  # (H, W, 3) in [0, 1]
    if heatmap.shape[:2] != image_rgb.shape[:2]:
        heatmap = np.array(
            Image.fromarray((heatmap * 255).astype(np.uint8)).resize(
                (image_rgb.shape[1], image_rgb.shape[0])
            ),
            dtype=np.float32,
        ) / 255.0
    blended = (1 - alpha) * image_rgb + alpha * heatmap
    blended = np.clip(blended * 255, 0, 255).astype(np.uint8)
    return Image.fromarray(blended)


def get_target_layer(model: torch.nn.Module, model_name: str) -> torch.nn.Module:
    """Return the conv block to hook for each supported architecture."""
    if model_name == "densenet121":
        return model.model.features  # last dense block + norm
    if model_name == "resnet50":
        return model.model.layer4
    if model_name == "baseline_cnn":
        return model.features
    raise ValueError(f"No target layer configured for model: {model_name}")
