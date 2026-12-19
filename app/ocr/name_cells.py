"""Read names inside ruled tables, independently of OCR text block boundaries."""
from functools import lru_cache
import re

import cv2
import numpy as np

from .diameter import diameter


@lru_cache(maxsize=1)
def name_engine():
    from rapidocr import RapidOCR, LangRec, ModelType, OCRVersion
    return RapidOCR(params={
        'Global.use_det': False, 'Global.use_cls': False,
        'Global.text_score': 0.25, 'Rec.lang_type': LangRec.CYRILLIC,
        'Rec.model_type': ModelType.MOBILE, 'Rec.ocr_version': OCRVersion.PPOCRV5,
        'Rec.rec_batch_num': 8, 'EngineConfig.onnxruntime.intra_op_num_threads': 2,
        'EngineConfig.onnxruntime.inter_op_num_threads': 1,
    })


def unwrap(cell):
    """Trim each printed line independently before joining wrapped names."""
    h,w = cell.shape[:2]
    mask = cv2.cvtColor(cell,cv2.COLOR_BGR2GRAY)<150
    lo,hi = h*2//5,h*3//5+1
    split = min(range(lo,hi),key=lambda y:(mask[y].sum(),abs(2*y-h)))
    strips = []
    for top,end in ((0,split),(split,h)):
        ink = mask[top:end]
        cols = np.flatnonzero(ink.any(axis=0))
        if not len(cols):
            continue
        region = cell[top:end,max(0,cols[0]-1):min(w,cols[-1]+2)]
        pad = max(split,h-split)-len(region)
        strips.append(cv2.copyMakeBorder(region,pad//2,pad-pad//2,0,2,
                                         cv2.BORDER_CONSTANT,value=(255,255,255)))
    return np.hstack(strips) if strips else cell


def name_cells(image, header, with_box=False):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    xs, ys = zip(*header)
    center = int(np.mean(xs))
    width = max(8, int(max(xs) - min(xs)))
    start = max(0, int(max(ys)))
    band = gray[start:, max(0,center-width):center+width]
    if not band.size:
        return
    lines = np.flatnonzero((band < 140).mean(axis=1) > .85) + start
    gaps = np.diff(lines)
    heights = gaps[(gaps >= 8) & (gaps <= width * 2)]
    if len(heights) < 3:
        return
    height = np.median(heights)
    pairs = [(int(a), int(b)) for a,b in zip(lines,lines[1:])
             if .75 * height <= b-a <= 1.85 * height]
    if len(pairs) < 3:
        return
    strip = gray[pairs[0][0]:pairs[-1][1]]
    borders = np.flatnonzero((strip < 145).mean(axis=0) > .90)
    left, right = borders[borders < center], borders[borders > center]
    if not len(left) or not len(right):
        return
    x, end = int(left[-1])+1, int(right[0])
    if not 2 * width < end-x < 12 * width:
        return
    for a,b in pairs:
        cell = image[a+1:b,x:end]
        ink = np.flatnonzero(cell.min(axis=(0,2)) < 155)
        if len(ink) < 4:
            continue
        cell = cell[:,max(0,ink[0]-2):ink[-1]+3]
        original_width = cell.shape[1]
        if b-a > 1.35 * height:
            # Read wrapped names as one line, keeping both printed fragments.
            cell = unwrap(cell)
        result = (a, b, cv2.resize(cell, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC))
        left_edge = x + max(0, int(ink[0])-2)
        bounds = [left_edge, a+1, min(end,left_edge+original_width), b]
        codes = []
        edges = [end]
        for line in right:
            if line - edges[-1] > 2:
                edges.append(int(line))
            if len(edges) == 3:
                break
        for l, r in zip(edges, edges[1:]):
            codes.append([l+1, a+1, r, b])
        yield (*result, bounds, codes) if with_box else result


def normalize_terms(text):
    def replace(match):
        word = match[0]
        fixed = word.translate(str.maketrans('na','па'))
        return fixed if fixed.lower() in {'папа','адаптер','мама'} else word
    return re.sub(r'[^\W\d_]+', replace, text)


def read_names(image, headers, case_id=None, source=''):
    cells = [(page,a,b,c,bounds,codes) for page,box in headers.items()
             for a,b,c,bounds,codes in name_cells(image, box, with_box=True)]
    if not cells:
        return []
    result = name_engine().recognize_txt([c for _,_,_,c,_,_ in cells])
    if result.txts is None or len(result.txts) != len(cells):
        return []
    names = []
    for (page,a,b,c,bounds,codes), raw, score in zip(cells, result.txts, result.scores):
        box = [0,0,c.shape[1],c.shape[0]]
        wrapped = c.shape[0] < 2*(b-a-1)
        block = dict(text=str(raw), bbox=box, wrapped=wrapped)
        text = diameter(block, c, case_id, source, product_name=True) or str(raw)
        names.append(dict(page=page, bounds=bounds, codes=codes, top=a, bottom=b, raw=str(raw),
                          diameter_confirmed=block.get('diameter_confirmed', False),
                          wrapped=wrapped, confirmed_marks=len(block.get('mark_positions',[])),
                          text=normalize_terms(text), score=float(score)))
    return names
