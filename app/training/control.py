"""Shared validation, learning-rate scheduling and checkpoint selection."""
from collections import defaultdict
from copy import deepcopy
from hashlib import sha256
from math import isfinite

import torch


class EarlyStopping:
    def __init__(self, model, optimizer, patience=3, delta=1e-4):
        self.model = model
        self.optimizer = optimizer
        self.patience = patience
        self.delta = delta
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=.5, patience=1, threshold=delta,
            threshold_mode='abs', min_lr=1e-6)
        self.history = []
        self.best = self.reference = float('inf')
        self.wait = self.best_epoch = 0
        self.weights = None

    def step(self, loss, val_loss, accuracy):
        if not all(map(isfinite, (loss, val_loss, accuracy))):
            raise ValueError('Некорректная ошибка обучения или проверки')
        epoch = len(self.history)+1
        rate = self.optimizer.param_groups[0]['lr']
        if val_loss < self.best:
            self.best = val_loss
            self.best_epoch = epoch
            self.weights = deepcopy(self.model.state_dict())
        if val_loss < self.reference-self.delta:
            self.reference = val_loss
            self.wait = 0
        else:
            self.wait += 1
        self.scheduler.step(val_loss)
        self.history.append(dict(epoch=epoch, loss=float(loss), val_loss=float(val_loss),
                                 val_acc=float(accuracy), lr=rate,
                                 next_lr=self.optimizer.param_groups[0]['lr']))
        return self.wait >= self.patience

    def stats(self):
        return dict(curve=list(self.history), best_epoch=self.best_epoch, wait=self.wait,
                    patience=self.patience, stopped=self.wait>=self.patience,
                    completed=len(self.history))

    def restore(self):
        if self.weights is None:
            raise ValueError('Нет контрольной точки обучения')
        self.model.load_state_dict(self.weights)
        self.model.eval()


def fingerprint(image):
    return sha256(image.tobytes()).digest()


def partition(samples, allow_single=False):
    """Split normalized pixels by class before augmentation. Never split copies."""
    groups = defaultdict(dict)
    labels = {}
    for image, label in samples:
        key = fingerprint(image)
        if labels.setdefault(key, label) != label:
            raise ValueError('Одинаковые изображения имеют разные метки. Проверьте разметку.')
        groups[label][key] = (image, label)
    train, validation, test = [], [], []
    for group in groups.values():
        items = [group[k] for k in sorted(group)]
        n = len(items)
        if n < 2 and not allow_single:
            raise ValueError('Для каждого класса нужны два разных изображения')
        count = max(1,n//5) if n >= 2 else 0
        final = max(1,n//5) if n >= 3 else 0
        test.extend(items[:final])
        validation.extend(items[final:final+count])
        train.extend(items[final+count:])
    return train, validation, test

