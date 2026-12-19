"""Second reading of the six ruled numeric fields for interactive imports."""
from functools import lru_cache
from decimal import Decimal
import re

from app.catalog import valid_gtin

import cv2
import numpy as np
import torch

from app.training.archive import FIELDS, ROOT, table_pages
from app.training.digits import load, predict, prepare

MODEL = ROOT/'data/training/digits/models/digits_full.pt'


@lru_cache(maxsize=1)
def _model(modified):
    torch.set_num_threads(3)
    return load(MODEL)


def read_digits(image, pages):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # The ruled grid is independent of the optional numeric classifier.
    model = _model(MODEL.stat().st_mtime_ns) if MODEL.is_file() else None
    cells, inputs = [], []
    for pairs, edges in table_pages(gray):
        page = next((i for i,(left,right) in enumerate(pages)
                     if left <= edges[0] < edges[-1] <= right),None)
        if page is None:
            continue
        for a,b in pairs:
            for field,l,r in zip(FIELDS,edges,edges[1:]):
                box = [int(l)+1,int(a)+1,int(r),int(b)]
                cells.append(dict(page=page,field=field,box=box,value=''))
                if model is not None:
                    inputs.append(prepare(gray[a+1:b,l+1:r]))
    for i in range(0,len(inputs),96):
        batch = torch.from_numpy(np.stack(inputs[i:i+96]))[:,None]
        for cell,text in zip(cells[i:i+96],predict(model,batch)):
            cell['value'] = text
    return cells


def primary_cells(cells, boxes, image, engine):
    """Use CNN only for unambiguous single blocks in a ruled table."""
    centers = np.asarray(boxes, dtype=float).mean(axis=1)
    groups = {}
    prices = []
    accepted = {}

    def accept(entry):
        index, cell = entry
        accepted[index] = cell['value']
        cell['primary'] = True

    for cell in cells:
        field, value = cell['field'], cell['value']
        if field == 'sku' or not re.fullmatch(r'-?[0-9]+(,[0-9]{1,3})?', value):
            continue
        x,y,r,b = cell['box']
        if b-y > 24:
            continue
        ids = np.flatnonzero((centers[:,0]>=x)&(centers[:,0]<r)&
                             (centers[:,1]>=y)&(centers[:,1]<b))
        if len(ids)!=1:
            continue
        entry = int(ids[0]),cell
        if field == 'barcode':
            if valid_gtin(value):
                accept(entry)
        elif field == 'price':
            if re.fullmatch(r'[0-9]+,[0-9]{2}', value):
                prices.append(entry)
        else:
            groups.setdefault((cell['page'],y,b),{})[field] = entry

    for fields in groups.values():
        if set(fields) != {'actual','book','diff'}:
            continue
        actual, book, diff = (Decimal(fields[k][1]['value'].replace(',','.'))
                              for k in ('actual','book','diff'))
        if actual>=0 and actual-book==diff:
            for entry in fields.values():
                accept(entry)

    # Arithmetic alone cannot detect a wrong price when the difference is zero.
    for i in range(0,len(prices),32):
        batch = prices[i:i+32]
        crops = []
        for _,cell in batch:
            x,y,r,b = cell['box']
            gray = cv2.cvtColor(image[y:b,x:r],cv2.COLOR_BGR2GRAY)
            scaled = cv2.resize(gray,None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC)
            crops.append(cv2.cvtColor(scaled,cv2.COLOR_GRAY2BGR))
        result = engine.recognize_txt(crops)
        if result.txts is None or result.scores is None or len(result.txts)!=len(batch):
            continue
        for entry, text, score in zip(batch,result.txts,result.scores):
            normalized = ''.join(str(text).split()).replace('.',',')
            if score>=.8 and normalized==entry[1]['value']:
                accept(entry)
    return accepted
