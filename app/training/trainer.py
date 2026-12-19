"""High-level training helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from .dataset import build_dataset, split_dataset
from .cnn import SimpleCNN, CNNTrainer


def train_cnn(
    data_dir,
    epochs: int = 5,
    batch_size: int = 8,
    lr: float = 1e-3,
    size: tuple = (64, 64),
    model_path: Optional[str] = None,
    document_types: Optional[List[str]] = None,
) -> Dict[str, Any]:
    X, y, class_names = build_dataset(data_dir, size=size)
    if document_types:
        wanted = set(document_types)
        keep = [i for i, c in enumerate(class_names) if c in wanted]
        if keep and len(keep) < len(class_names):
            mask = np.isin(y, keep)
            X = X[mask]
            remap = {old: new for new, old in enumerate(keep)}
            y = np.array([remap[int(v)] for v in y[mask]], dtype=np.int64)
            class_names = [class_names[i] for i in keep]
    Xtr, ytr, Xva, yva = split_dataset(X, y)
    model = SimpleCNN(in_channels=1, num_classes=len(class_names), filters=16)
    trainer = CNNTrainer(model, epochs=epochs, batch_size=batch_size, lr=lr)
    history = trainer.fit(Xtr, ytr, Xva, yva)
    val_acc = trainer.evaluate(Xva, yva) if len(Xva) else None
    if model_path:
        Path(model_path).parent.mkdir(parents=True, exist_ok=True)
        trainer.save(model_path)
    return {
        "class_names": class_names,
        "history": history,
        "val_accuracy": val_acc,
        "model_path": model_path,
        "train_size": len(Xtr),
        "val_size": len(Xva),
    }


def train_document_type_cnn(*args, **kwargs):
    return train_cnn(*args, **kwargs)
