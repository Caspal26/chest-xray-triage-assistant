"""
Grad-CAM for the small CXR CNN.

The series' earlier imaging projects explained predictions with SHAP over
handcrafted features. That is not available here — the model reads pixels —
so we use gradient-weighted class activation mapping over the final conv
block instead: it shows *where* in the radiograph the evidence sat.

Read it as a sanity check ("is the model looking at lung fields or at the
image border?"), never as a lesion segmentation.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def gradcam(model, image: np.ndarray) -> np.ndarray:
    """Return a 64x64 saliency map in 0..1 for a single [1,H,W] image."""
    model.eval()
    x = torch.as_tensor(image, dtype=torch.float32).unsqueeze(0)  # [1,1,H,W]
    x.requires_grad_(False)

    fmap = model.features(x)          # [1,C,8,8]
    fmap.retain_grad()
    logit = model.head(fmap)          # [1]
    model.zero_grad(set_to_none=True)
    logit.backward()

    grads = fmap.grad                              # [1,C,8,8]
    weights = grads.mean(dim=(2, 3), keepdim=True)  # channel importance
    cam = F.relu((weights * fmap).sum(dim=1, keepdim=True))  # [1,1,8,8]
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
    cam = cam.detach().numpy()[0, 0]

    lo, hi = float(cam.min()), float(cam.max())
    if hi - lo < 1e-12:
        return np.zeros_like(cam)
    return (cam - lo) / (hi - lo)


def overlay(image: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend a heat map over the grayscale radiograph -> RGB uint8."""
    gray = np.asarray(image).reshape(image.shape[-2], image.shape[-1])
    rgb = np.stack([gray, gray, gray], axis=-1)
    heat = np.stack([cam, np.clip(1.0 - np.abs(cam - 0.5) * 2, 0, 1) * 0.6, 1.0 - cam], axis=-1)
    blended = (1 - alpha) * rgb + alpha * heat * (cam[..., None] > 0.25)
    return (np.clip(blended, 0, 1) * 255).astype(np.uint8)
