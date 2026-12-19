"""Dataset helpers for document-type training."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Tuple

try:
    import numpy as np
except Exception:  # pragma: no cover
    np = None

try:
    from PIL import Image
except Exception:  # pragma: no cover
    Image = None


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}


def _require_numpy():
    if np is None:
        raise RuntimeError("numpy is required for training dataset preparation")
    return np


def _require_pil():
    if Image is None:
        raise RuntimeError("Pillow is required for image loading")
    return Image


def list_images(root: Path) -> List[Path]:
    root = Path(root)
    if not root.exists():
        return []
    out = []
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            out.append(p)
    return out


def load_image_array(path: Path, size: Tuple[int, int] = (64, 64)):
    _require_numpy()
    PILImage = _require_pil()
    img = PILImage.open(path).convert("L").resize(size)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return arr


def build_dataset(data_dir, size: Tuple[int, int] = (64, 64)):
    """Build dataset from folder structure: data_dir/<class_name>/*.{png,jpg,...}

    Returns (X, y, class_names).
    X shape: (N, 1, H, W)
    y shape: (N,)
    """
    _require_numpy()
    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")
    class_names = sorted([d.name for d in data_dir.iterdir() if d.is_dir()])
    if not class_names:
        raise ValueError(f"No class folders found in {data_dir}")
    X: List = []
    y: List = []
    for idx, cname in enumerate(class_names):
        files = list_images(data_dir / cname)
        for f in files:
            try:
                arr = load_image_array(f, size=size)
                X.append(arr[None, ...])
                y.append(idx)
            except Exception:
                continue
    if not X:
        raise ValueError(f"No images found in dataset {data_dir}")
    Xn = np.stack(X, axis=0)
    yn = np.asarray(y, dtype=np.int64)
    return Xn, yn, class_names


def split_dataset(X, y, train_ratio: float = 0.8, seed: int = 42):
    _require_numpy()
    n = len(X)
    idx = np.arange(n)
    rng = np.random.default_rng(seed)
    rng.shuffle(idx)
    cut = max(1, min(n - 1, int(n * train_ratio))) if n > 1 else 1
    tr, va = idx[:cut], idx[cut:]
    if len(va) == 0:
        va = tr[:1]
    return X[tr], y[tr], X[va], y[va]
