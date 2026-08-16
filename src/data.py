"""
Data layer — PneumoniaMNIST (MedMNIST v2).

REAL, public, de-identified data. Source: MedMNIST v2 (Yang et al., Scientific
Data 2023), which repackages the pediatric chest X-ray collection of
Kermany et al. (2018), Guangzhou Women and Children's Medical Center.
Licensed CC BY 4.0. Nothing here is private or identifiable patient data.

We download the official 64x64 grayscale .npz once and use MedMNIST's own
train / val / test split so results are comparable to published numbers and
no split leakage is possible.
"""

from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATA_URL = "https://zenodo.org/records/10519652/files/pneumoniamnist_64.npz"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_PATH = DATA_DIR / "pneumoniamnist_64.npz"

CLASS_NAMES = {0: "Normal", 1: "Pneumonia"}
IMG_SIZE = 64


@dataclass
class Split:
    """One data split: images as float32 [N,1,H,W] in 0..1, labels as int [N]."""

    images: np.ndarray
    labels: np.ndarray

    def __len__(self) -> int:
        return int(self.images.shape[0])

    @property
    def prevalence(self) -> float:
        return float(self.labels.mean())


def download(force: bool = False) -> Path:
    """Fetch the official npz if we do not already have it."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if DATA_PATH.exists() and not force:
        return DATA_PATH
    print(f"Downloading PneumoniaMNIST (64px) from {DATA_URL} ...")
    urllib.request.urlretrieve(DATA_URL, DATA_PATH)
    print(f"  saved -> {DATA_PATH}  ({DATA_PATH.stat().st_size/1e6:.1f} MB)")
    return DATA_PATH


def _prep(images: np.ndarray, labels: np.ndarray) -> Split:
    x = images.astype(np.float32) / 255.0
    if x.ndim == 3:  # [N,H,W] -> [N,1,H,W]
        x = x[:, None, :, :]
    y = labels.astype(np.int64).reshape(-1)
    return Split(images=x, labels=y)


def load_splits() -> dict[str, Split]:
    """Load the official MedMNIST train/val/test splits."""
    download()
    with np.load(DATA_PATH) as z:
        return {
            "train": _prep(z["train_images"], z["train_labels"]),
            "val": _prep(z["val_images"], z["val_labels"]),
            "test": _prep(z["test_images"], z["test_labels"]),
        }


def summary(splits: dict[str, Split]) -> list[dict]:
    rows = []
    for name, s in splits.items():
        n_pos = int(s.labels.sum())
        rows.append(
            {
                "split": name,
                "studies": len(s),
                "normal": len(s) - n_pos,
                "pneumonia": n_pos,
                "prevalence": round(s.prevalence, 4),
            }
        )
    return rows


if __name__ == "__main__":
    sp = load_splits()
    for row in summary(sp):
        print(row)
