from collections import Counter

import cv2
from pydantic import BaseModel

from .name_cells import name_engine, normalize_terms
from .diameter import TOKEN


class RetryCell(BaseModel):
    box: tuple[int, int, int, int]
    is_name: bool = False
    confirmed_name: str = ''


def variants(image, cell):
    x, y, right, bottom = cell.box
    h, w = image.shape[:2]
    if not (0 <= x < right <= w and 0 <= y < bottom <= h):
        return []
    if right-x > 1600 or bottom-y > 180:
        return []
    crop = image[y:bottom, x:right]
    if not cell.is_name:
        return [cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
                for k in (2, 3, 4)]
    crop = cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    contrast = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
    sharp = cv2.addWeighted(gray, 2, cv2.GaussianBlur(gray, (5, 5), 1), -1, 0)
    return [cv2.cvtColor(cv2.resize(v, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC),
                         cv2.COLOR_GRAY2BGR) for v in (gray, contrast, sharp)]


def consensus(groups, is_name, confirmed_name=''):
    votes = Counter()
    sources = []
    examples = {}
    for group in groups:
        seen = set()
        for text, score in group:
            if score < .80 or not text:
                continue
            value = ' '.join(str(text).split())
            if is_name:
                value = normalize_terms(value)
                # Count votes together only if every digit and the rest of
                # the name match the candidate with a CNN-confirmed mark.
                if confirmed_name.count('Ø') == 1:
                    pos = confirmed_name.index('Ø')
                    if TOKEN.match(value, pos):
                        marked = value[:pos]+'Ø'+value[pos+1:]
                        if marked.casefold() == confirmed_name.casefold():
                            value = marked
            elif value.replace(' ', '').isdigit():
                value = value.replace(' ', '')
            key = value.casefold() if is_name else value
            if not key:
                continue
            votes[key] += 1
            seen.add(key)
            examples.setdefault(key, value)
        sources.append(seen)
    for key, count in votes.most_common(1):
        if count >= 4 and len(sources) == 2 and all(key in s for s in sources):
            return examples[key]
    return None


def retry_cells(image, cells, tiny):
    engines = (name_engine(), tiny)
    answers = [None] * len(cells)
    for start in range(0, len(cells), 6):
        batch, indices = [], []
        for i in range(start, min(start+6, len(cells))):
            crops = variants(image, cells[i])
            if crops:
                batch.extend(crops)
                indices.append(i)
        if not batch:
            continue
        passes = []
        for engine in engines:
            result = engine.recognize_txt(batch)
            if result.txts is None or result.scores is None or len(result.txts) != len(batch) or len(result.scores) != len(batch):
                break
            passes.append(list(zip(result.txts, result.scores)))
        for j, i in enumerate(indices):
            answers[i] = consensus([p[j*3:j*3+3] for p in passes], cells[i].is_name,
                                   cells[i].confirmed_name)
    return answers
