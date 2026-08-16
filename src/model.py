"""
A deliberately small chest X-ray CNN.

Series convention is "keep imaging models light". This is a 4-block CNN
(~0.1M parameters) that trains on CPU in a couple of minutes. The last conv
block keeps an 8x8 spatial map on purpose so Grad-CAM has something to
localise with.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def _block(cin: int, cout: int, pool: bool = True) -> nn.Sequential:
    layers: list[nn.Module] = [
        nn.Conv2d(cin, cout, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    ]
    if pool:
        layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers)


class SmallCXRNet(nn.Module):
    """64x64 grayscale in -> single logit out (pneumonia vs normal)."""

    def __init__(self, width: int = 16, p_drop: float = 0.30) -> None:
        super().__init__()
        w = width
        self.b1 = _block(1, w)          # 64 -> 32
        self.b2 = _block(w, w * 2)      # 32 -> 16
        self.b3 = _block(w * 2, w * 4)  # 16 -> 8
        self.b4 = _block(w * 4, w * 8, pool=False)  # stays 8x8 (Grad-CAM layer)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(p_drop)
        self.fc = nn.Linear(w * 8, 1)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """Final conv feature map, [N, 8*width, 8, 8] — the Grad-CAM target."""
        x = self.b1(x)
        x = self.b2(x)
        x = self.b3(x)
        return self.b4(x)

    def head(self, fmap: torch.Tensor) -> torch.Tensor:
        z = self.pool(fmap).flatten(1)
        return self.fc(self.drop(z)).squeeze(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
