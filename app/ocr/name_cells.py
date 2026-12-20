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


def line_strips(cell):
    """Split at the least occupied scanline near the middle of a tall cell."""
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
        strips.append(region)
    return strips


def unwrap(cell):
    strips = line_strips(cell)
    if len(strips)!=2:
        return cell
    height = max(map(len,strips))
    def pad(region):
        extra = height-len(region)
        return cv2.copyMakeBorder(region,extra//2,extra-extra//2,0,2,
                                  cv2.BORDER_CONSTANT,value=(255,255,255))
    return np.hstack([pad(s) for s in strips])


def has_two_lines(cell):
    # Rows can all be tall, so the height distribution alone is insufficient.
    if len(cell)<10:
        return False
    ink = (cell.min(axis=2)<150).sum(axis=1)
    mid = len(ink)//2
    return (min(ink[mid-1:mid+2])<=1 and
            min(np.count_nonzero(s>=3) for s in (ink[:mid],ink[mid+1:]))>=4)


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
    # A majority of wrapped names must not exclude the shorter rows.
    height = np.percentile(heights, 20, method='lower')
    pairs = [(int(a), int(b)) for a,b in zip(lines,lines[1:])
             if .56 * height <= b-a <= 1.9 * height]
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
        if b-a > 1.35 * height or has_two_lines(cell):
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
    text = re.sub(r'[^\W\d_]+', replace, text)
    text = re.sub(r'(?<=\d)[BВ][тTt](?!\w)', 'Вт', text)
    text = re.sub(r'\bавтоматичес(?:м|ми|к|км)й\b', 'автоматический', text, flags=re.I)
    text = re.sub(r'\bдис(?:юв|ю|в)ая\b', 'дисковая', text, flags=re.I)
    text = re.sub(r'\bпромышпенный\b', 'промышленный', text, flags=re.I)
    text = re.sub(r'\b[ЕE][РP][АA]\b', 'EPA', text)
    text = re.sub(r'\bапарат\b', 'аппарат', text)
    text = re.sub(r'\bмикоер\b', 'миксер', text)
    if 'EPA (' in text:
        text = re.sub(r'(?<!\d)(\d{3,4})8т(?=\s*\)|$)', r'\1Вт', text)
    # Only normalize Cyrillic lookalikes in otherwise Latin model codes.
    latin = str.maketrans('АВЕКМНОРСТХ','ABEKMHOPCTX')
    return re.sub(r'[A-ZА-Я]{2,}(?=[-/\d])|(?<=\d)[A-ZА-Я]{2,}\b',
                  lambda m: m[0].translate(latin) if re.search('[A-Z]',m[0]) else m[0],text)


def read_lines(image, cells):
    """Read the two halves independently so a long first line cannot hide the suffix."""
    inputs, indices = [], []
    for i,(_,a,b,c,(left,top,right,bottom),_) in enumerate(cells):
        if c.shape[0]>=2*(b-a-1):
            continue
        strips=line_strips(image[top:bottom,left:right])
        if len(strips)!=2 or min(s.shape[1] for s in strips)<12:
            continue
        indices.append(i)
        for strip in strips:
            gray=cv2.cvtColor(strip,cv2.COLOR_BGR2GRAY)
            padded=cv2.copyMakeBorder(gray,1,1,3,3,cv2.BORDER_CONSTANT,value=255)
            scaled=cv2.resize(padded,None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC)
            inputs.append(cv2.cvtColor(scaled,cv2.COLOR_GRAY2BGR))
    if not inputs:
        return {}
    result=name_engine().recognize_txt(inputs)
    if (result.txts is None or result.scores is None or
            len(result.txts)!=len(inputs) or len(result.scores)!=len(inputs)):
        return {}
    out={}
    for j,i in enumerate(indices):
        lines=[s.strip() for s in result.txts[2*j:2*j+2]]
        scores=result.scores[2*j:2*j+2]
        if not all(lines) or min(scores)<.6:
            continue
        text=' '.join(lines)
        confidence=sum(len(s)*v for s,v in zip(lines,scores))/sum(map(len,lines))
        out[i]=(text,float(confidence))
    return out


def read_names(image, headers, case_id=None, source=''):
    cells = [(page,a,b,c,bounds,codes) for page,box in headers.items()
             for a,b,c,bounds,codes in name_cells(image, box, with_box=True)]
    if not cells:
        return []
    result = name_engine().recognize_txt([c for _,_,_,c,_,_ in cells])
    if result.txts is None or len(result.txts) != len(cells):
        return []
    separate=read_lines(image,cells)
    names = []
    for i,((page,a,b,c,bounds,codes), raw, score) in enumerate(zip(cells, result.txts, result.scores)):
        box = [0,0,c.shape[1],c.shape[0]]
        wrapped = c.shape[0] < 2*(b-a-1)
        joined=str(raw)
        use_lines=i in separate and separate[i][1]>=.85 and not re.search(r'Ø|[мМ]/[мпМП]',joined)
        if use_lines:
            raw,score=separate[i]
        block = dict(text=str(raw), bbox=box, wrapped=wrapped)
        text = diameter(block, c, case_id, source, product_name=True) or str(raw)
        names.append(dict(page=page, bounds=bounds, codes=codes, top=a, bottom=b, raw=str(raw),
                          diameter_confirmed=block.get('diameter_confirmed', False),
                          wrapped=wrapped, line_reading=use_lines,
                          confirmed_marks=len(block.get('mark_positions',[])),
                          text=normalize_terms(text), score=float(score)))
    return names
