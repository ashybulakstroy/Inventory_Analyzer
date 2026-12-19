"""CPU digit recognizer for cropped, single-line inventory cells."""
import itertools
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

ALPHABET = '_0123456789,-'


def prepare(gray):
    """Trim vertical whitespace and preserve width relative to the printed font."""
    ink = np.clip((215. - gray.astype(np.float32)) / 185., 0, 1)
    ys, xs = np.where(ink > .37)
    result = np.zeros((16, 112), np.float32)
    if len(xs):
        crop = ink[ys.min():ys.max()+1, xs.min():xs.max()+1]
        # The two report scales have 5 and ~7 pixels per digit.
        scale = 1.4 if gray.shape[1] in (52,70,39,36,41,59) else 1.
        w = min(106, round(crop.shape[1]*scale))
        result[2:13, 3:3+w] = cv2.resize(crop, (w,11), interpolation=cv2.INTER_LINEAR)
    return result


def build():
    return nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d((2,1)),
        nn.Conv2d(32, 48, 3, padding=1), nn.BatchNorm2d(48), nn.ReLU(),
        nn.Conv2d(48, 64, (4,3), padding=(0,1)), nn.BatchNorm2d(64), nn.ReLU(),
        nn.Conv2d(64, len(ALPHABET), 1), nn.Flatten(2),
    )


@torch.inference_mode()
def predict(model, batch):
    labels = model.eval()(batch).argmax(1).tolist()
    return [''.join(ALPHABET[k] for k, _ in itertools.groupby(seq) if k) for seq in labels]


def load(path: Path):
    model = build()
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    return model.eval()

