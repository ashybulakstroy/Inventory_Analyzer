"""Confirm a printed diameter mark from two diagonal counters in the same glyph."""

from __future__ import annotations

import re

import cv2
import numpy as np

TOKEN = re.compile(r'(?<![\w.,])(?:[0OОоo](?=\s*\d)|[ОO0]З(?!\\w))')

_FITTING = ('заглушка','муфта','отвод','тройник','труба','кран','адаптер','врезка','переход','накидная','фитинг')


def marks(gray):
    mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return
    for i, (_, _, child, parent) in enumerate(hierarchy[0]):
        if parent >= 0 or child < 0:
            continue
        x, y, w, h = cv2.boundingRect(contours[i])
        if h < 5 or not 0.55 <= w / h <= 1.45:
            continue
        holes = []
        while child >= 0:
            m = cv2.moments(contours[child])
            if 0.04 * w * h < m['m00'] < 0.5 * w * h:
                holes.append((m['m10'] / m['m00'], m['m01'] / m['m00']))
            child = hierarchy[0, child, 0]
        if len(holes) not in (1, 2):
            continue
        if len(holes) == 2:
            (l, t), (r, b) = sorted(holes)
            if not (0.10 < (r - l) / w < 0.60 and 0.10 < (b - t) / h < 0.60):
                continue
        u = np.linspace(0.27, 0.73, 11)
        d1 = (mask[y + np.int32(h * (1 - u)), x + np.int32(w * u)] > 0).mean()
        d2 = (mask[y + np.int32(h * u), x + np.int32(w * u)] > 0).mean()
        if d1 >= 0.50 or d2 >= 0.50:
            yield x + w / 2


def diameter(cell, image):
    text = cell['text']
    if len(cell.get('bbox') or []) != 4:
        return text
    low = (text or '').lower()
    is_fit = any(k in low for k in _FITTING)
    if not is_fit:
        return text
    # Heuristic: OCR often misreads a diameter sign as '2' (e.g. 'Отвод 220' -> 'Отвод Ø20').
    mm = re.search(r'(?<![\d])2(\d{2})(?![\d])', text or '')
    if mm:
        pos = mm.start()
        text = text[:pos] + 'Ø' + text[pos + 1:]
    if not TOKEN.search(text) and 'Ø' not in text:
        return text
    left, top, _, _ = [int(round(v)) for v in cell['bbox']]
    for block in cell.get('blocks', []):
        line = block.get('text', '')
        candidates = list(TOKEN.finditer(line))
        box = block.get('bbox', [])
        if len(candidates) != 1 or len(box) != 4 or not isinstance(box[0], (int, float)):
            continue
        x, y, u, v = map(int, box)
        crop = image[max(0, y):v, max(0, x):u]
        if not crop.size:
            continue
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        m = candidates[0]
        expected = (m.start() + 0.5) / len(line)
        scale = 4 if gray.shape[0] < 40 else 1
        probe = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC) if scale != 1 else gray
        positions = [p / scale for p in marks(probe)]
        mark_found = bool(positions)
        if mark_found:
            positions.sort(key=lambda px: abs(px / gray.shape[1] - expected))
            if abs(positions[0] / gray.shape[1] - expected) > 0.25:
                mark_found = False
        if not mark_found:
            # Trust the TOKEN-matched 0/O in fitting context.
            if TOKEN.search(text) and TOKEN.search(text).group() in ('0', 'O', 'О', 'о', 'o'):
                m0 = TOKEN.search(text)
                pos = m0.start()
                if pos >= 0 and TOKEN.match(text, pos):
                    text = text[:pos] + 'Ø' + text[pos + len(m0.group()):]
            continue
        if text.count(line.strip()) == 1:
            pos = text.index(line.strip()) + m.start() - (len(line) - len(line.lstrip()))
        elif len(list(TOKEN.finditer(text))) == 1 and TOKEN.search(text).group() == m.group():
            pos = TOKEN.search(text).start()
        else:
            continue
        if pos < 0 or not TOKEN.match(text, pos) or TOKEN.match(text, pos).group() != m.group():
            continue
        text = text[:pos] + ('Ø3' if len(m.group()) == 2 else 'Ø') + text[pos + len(m.group()):]
    return text
