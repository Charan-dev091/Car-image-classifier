"""Grad-CAM for timm CNNs: shows which pixels drove a prediction.

Uses the model's final feature map (forward_features) and the gradient of the chosen
class score with respect to it. Works for CNN backbones such as EfficientNet,
ResNet and ConvNeXt, whose features have shape (batch, channels, height, width).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def grad_cam(model: torch.nn.Module, x: torch.Tensor, class_idx: int | None = None) -> tuple[np.ndarray, int]:
    model.eval()
    # Gradients must reach the feature map even when the backbone is frozen (linear probe),
    # so we track gradients from the input instead of relying on the weights.
    x = x.detach().clone().requires_grad_(True)
    feats = model.forward_features(x)
    if feats.dim() != 4:
        raise ValueError("Grad-CAM here expects a CNN feature map (B, C, H, W).")
    feats.retain_grad()
    logits = model.forward_head(feats)
    if class_idx is None:
        class_idx = int(logits.argmax(1))
    model.zero_grad()
    logits[0, class_idx].backward()

    weights = feats.grad.mean(dim=(2, 3), keepdim=True)          # importance of each channel
    cam = F.relu((weights * feats).sum(dim=1, keepdim=True))       # weighted sum of channels
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = cam.detach().cpu().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam, class_idx


def overlay(image: Image.Image, cam: np.ndarray, alpha: float = 0.45) -> Image.Image:
    """Blend a red-yellow heatmap over the image."""
    import matplotlib

    image = image.resize((cam.shape[1], cam.shape[0]))
    heat = (matplotlib.colormaps["jet"](cam)[..., :3] * 255).astype(np.uint8)
    blended = (1 - alpha) * np.asarray(image, dtype=np.float32) + alpha * heat
    return Image.fromarray(blended.clip(0, 255).astype(np.uint8))
