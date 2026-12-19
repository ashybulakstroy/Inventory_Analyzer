"""CNN for document-type classification using PyTorch (ready-made modules)."""

from __future__ import annotations

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
except Exception as e:  # pragma: no cover
    torch = None
    nn = None
    optim = None
    _TORCH_ERROR = e
else:
    _TORCH_ERROR = None


def _to_tensor(X):
    if torch is None:
        raise RuntimeError("PyTorch is required for CNN training")
    if isinstance(X, torch.Tensor):
        t = X
    else:
        arr = np.asarray(X, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[:, None, :, :]
        t = torch.from_numpy(arr)
    if t.dtype != torch.float32:
        t = t.float()
    return t


class TorchCNN(nn.Module if nn is not None else object):
    def __init__(self, in_channels: int = 1, num_classes: int = 2, filters: int = 16):
        if torch is None:
            raise RuntimeError(f"PyTorch is required: {_TORCH_ERROR}")
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, filters, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(filters, filters * 2, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.pool = nn.AdaptiveAvgPool2d((4, 4))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(filters * 2 * 4 * 4, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes),
        )

    def forward(self, X):
        t = _to_tensor(X)
        x = self.features(t)
        x = self.pool(x)
        return self.classifier(x)


# Backwards-friendly aliases
SimpleCNN = TorchCNN


class CNNTrainer:
    def __init__(self, model, epochs: int = 5, batch_size: int = 8, lr: float = 1e-3, device: str = None):
        if torch is None:
            raise RuntimeError(f"PyTorch is required: {_TORCH_ERROR}")
        self.model = model
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.criterion = nn.CrossEntropyLoss()
        self.history = []

    def fit(self, X, y, X_val=None, y_val=None):
        X = _to_tensor(X)
        y = torch.as_tensor(np.asarray(y), dtype=torch.long)
        n = len(X)
        for ep in range(self.epochs):
            self.model.train()
            perm = torch.randperm(n)
            losses = []
            for i in range(0, n, self.batch_size):
                idx = perm[i : i + self.batch_size]
                xb = X[idx].to(self.device)
                yb = y[idx].to(self.device)
                self.optimizer.zero_grad()
                out = self.model(xb)
                loss = self.criterion(out, yb)
                loss.backward()
                self.optimizer.step()
                losses.append(float(loss.item()))
            train_loss = float(np.mean(losses)) if losses else 0.0
            val_acc = None
            if X_val is not None and y_val is not None and len(X_val):
                val_acc = self.evaluate(X_val, y_val)
            self.history.append({"epoch": ep + 1, "loss": train_loss, "val_acc": val_acc})
        return self.history

    def predict(self, X):
        self.model.eval()
        with torch.no_grad():
            out = self.model(_to_tensor(X).to(self.device))
            return out.argmax(dim=1).cpu().numpy()

    def evaluate(self, X, y):
        preds = self.predict(X)
        y = np.asarray(y)
        if len(y) == 0:
            return 0.0
        return float((preds == y).mean())

    def save(self, path):
        import os

        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save(self.model.state_dict(), path)

    @classmethod
    def load(cls, path, model=None, **kwargs):
        if model is None:
            # cannot infer num_classes; default
            model = TorchCNN()
        model.load_state_dict(torch.load(path, map_location="cpu"))
        return cls(model, epochs=0, **kwargs)
