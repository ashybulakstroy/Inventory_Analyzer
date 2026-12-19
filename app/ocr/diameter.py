"""Confirm diameter marks from pixels, never from a size alone."""
import logging
import re

import cv2
import numpy as np

from app.training.diameter import probability, record

TOKEN = re.compile(r'(?<!\d)[0OoОо268ФфВBØø⌀](?=\s*\d{2,3}(?!\d))')
FITTING = re.compile(r'ppr|[рp]{2}[rр]|заглуш|муфт|отвод|тройник|труб|кран|адаптер|врезк|переход|накидн|фитинг|клипс|крестов|угол|\bмост', re.I)
OMITTED = re.compile(r'(?<!\S)(?=\d{2}(?!\d))')


def extract(gray, text, pos):
    """Locate the first glyph of the size, using gaps between printed words."""
    mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    ys,xs = np.where(mask)
    if not len(xs):
        return
    h = int(ys.max()-ys.min()+1)
    if h<5:
        return
    ink = np.unique(xs)
    expected = ink[0] + (ink[-1]-ink[0]+1)*pos/len(text)
    starts = ink[np.r_[True, np.diff(ink)>max(1,h*.22)]]
    left = int(min(starts,key=lambda x:abs(x-expected)))
    if abs(left-expected)>max(h*.7,gray.shape[1]*.09):
        return
    region = mask[:,left:left+round(h*.95)]
    yy = np.where(region)[0]
    top,bottom = int(yy.min()),int(yy.max())+1
    height = bottom-top
    if height < .6*h:
        return
    projection = mask[top:bottom,left:left+round(height*1.16)].sum(0)
    lo = max(2,round(height*.56))
    if len(projection)<=lo:
        return
    end = lo+int(np.argmin(projection[lo:]))
    if projection[end] > 255*height*.2:
        end = min(len(projection),round(height*.88))
    while end>lo and projection[end-1]==0:
        end-=1
    return gray[top:bottom,left:left+end]


def diameter(cell, image, case_id=None, source='', *, product_name=False):
    text = cell['text']
    if not text or image is None:
        return text
    # A ruled name cell already identifies the field. Keep the keyword filter
    # for free-standing OCR blocks, which can also be codes and quantities.
    matches = list(TOKEN.finditer(text))
    # Wrapped names can lose a mark completely. Inspect the start of the
    # printed size without consuming its first digit in the OCR string.
    if not matches and product_name and cell.get('wrapped'):
        matches = list(OMITTED.finditer(text))
    if not FITTING.search(text) and not (
        product_name and re.search(r'[а-яёa-z]{3}', text, re.I) and matches
    ):
        return text
    x,y,u,v = map(round,cell['bbox'])
    crop = image[max(y,0):v,max(x,0):u]
    if not crop.size:
        return text
    gray = cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY) if crop.ndim==3 else crop
    readings = []
    for match in reversed(matches):
        glyph = extract(gray,cell['text'],match.start())
        if glyph is None:
            continue
        try:
            score = probability(glyph)
        except Exception:
            logging.exception('Diameter CNN unavailable')
            score = 0.
        if score >= (.995 if not match.group() else .97):
            text = text[:match.start()]+'Ø'+text[match.end():]
            cell['diameter_confirmed'] = True
            cell.setdefault('mark_positions',[]).append(match.start())
        readings.append((score,glyph))
    if case_id:
        for score,glyph in readings:
            try:
                record(case_id,source,cell['text'],text,score,glyph,gray)
            except Exception:
                logging.exception('Cannot store diameter sample for %s',case_id)
    if case_id and not readings and re.search(r'\d{2}',text):
        # Keep the row for diagnosis even when segmentation missed the glyph.
        try:
            record(case_id,source,cell['text'],text,-1,gray,gray)
        except Exception:
            logging.exception('Cannot store diameter row for %s',case_id)
    return text
