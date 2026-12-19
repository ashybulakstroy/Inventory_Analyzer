"""Build a digit dataset from imported inventories, grouped by source image."""
import csv
import hashlib
import json
import re
import sqlite3
from decimal import Decimal
from pathlib import Path

import cv2
import numpy as np

from app.catalog import valid_gtin
from .dataset import list_images
from .train_digits import ROOT

FIELDS = ('sku','barcode','actual','book','diff','price')
COLUMNS = ('file','row','field','box','split','label','tiny','source')
ARCHIVE = ROOT/'data/archive'
INDEX = ROOT/'data/training/digits/cells.csv'


def unique_files(paths):
    unique = {}
    for path in paths:
        unique.setdefault(hashlib.sha256(path.read_bytes()).hexdigest(), path)
    return unique


def table_pages(gray):
    """Find horizontal rules, then the six rightmost numeric columns."""
    height, width = gray.shape
    # A cropped last sheet may be wider than tall. Its rules span the centre.
    kernel = np.ones((1,max(1,int(width*.70))),np.uint8)
    rules = cv2.morphologyEx((gray<190).astype('uint8'),cv2.MORPH_OPEN,kernel,borderValue=0)
    spread = width > 1.25 * height and rules.any(axis=1).sum()<3
    for off in ([0,width//2] if spread else [0]):
        end = off+width//2 if spread else width
        lines = np.flatnonzero((gray[:,off:end] < 155).mean(1) > .78)
        if len(lines) < 4:
            continue
        lines = lines[np.r_[np.diff(lines)>2,True]]
        pairs = [(a,b) for a,b in zip(lines,lines[1:]) if 9<=b-a<=65]
        if len(pairs)<2:
            continue
        strip = gray[pairs[0][0]:pairs[-1][1],off:end]
        edges = np.flatnonzero((strip<170).mean(0)>.85)+off
        if not len(edges):
            continue
        edges = edges[np.r_[np.diff(edges)>3,True]]
        edges = edges[(edges>off+8)&(edges<end-10)][-7:]
        if len(edges)==7 and min(np.diff(edges))>=30:
            yield pairs[1:],edges


def read_index(path=INDEX):
    if not path.exists():
        return []
    with path.open(encoding='utf8',newline='') as f:
        return list(csv.DictReader(f))


def save_index(records,path=INDEX):
    path.parent.mkdir(exist_ok=True)
    with path.open('w',encoding='utf8',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(records)


def accepted(field,text,stored):
    if not text.isascii():
        return False
    if field=='barcode':
        return valid_gtin(text) and (not stored or stored==text)
    if field=='sku':
        return text.isdigit() and text==stored
    if not re.fullmatch(r'-?[0-9]+(,[0-9]{1,3})?',text):
        return False
    try:
        return Decimal(text.replace(',','.'))==Decimal(stored.replace(',','.'))
    except ArithmeticError:
        return False


def collect(report):
    from app.ocr.service import _get_engine, _lock
    files = unique_files(list_images(ARCHIVE))
    db = sqlite3.connect((ROOT/'data/output/inventory.sqlite3').as_uri()+'?mode=ro',uri=True)
    try:
        revisions = dict(db.execute('SELECT digest,rows FROM revisions'))
        if db.execute("SELECT 1 FROM sqlite_master WHERE name='revision_files'").fetchone():
            for digest,first,last,rows in db.execute('''SELECT f.digest,f.row_start,f.row_end,r.rows
                    FROM revision_files f JOIN revisions r ON f.revision_id=r.id WHERE f.role!='single' '''):
                revisions[digest] = json.dumps(json.loads(rows)[first-1:last])
    finally:
        db.close()
    records = []
    skipped = []
    for i,(digest,path) in enumerate(sorted(files.items())):
        report(i,len(files),path.name,samples=len(records))
        rows = json.loads(revisions.get(digest,'[]'))
        gray = cv2.imread(str(path),0)
        grid = [(a,b,v) for pairs,v in table_pages(gray) for a,b in pairs] if gray is not None else []
        if not rows or len(rows)!=len(grid):
            skipped.append(path.name)
            continue
        cells = []
        for n,((a,b,v),row) in enumerate(zip(grid,rows),1):
            for field,l,r in zip(FIELDS,v,v[1:]):
                crop = gray[a+1:b,l+1:r]
                img = cv2.resize(crop,None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC)
                cells.append((n,field,f'{l+1} {a+1} {r} {b}',str(row.get(field,'')),img))
        for start in range(0,len(cells),32):
            batch = cells[start:start+32]
            with _lock:
                res = _get_engine().recognize_txt([cv2.cvtColor(c[-1],cv2.COLOR_GRAY2BGR) for c in batch])
            if res.txts is None or res.scores is None or len(res.txts)!=len(batch):
                continue
            for (n,field,box,stored,_),raw,score in zip(batch,res.txts,res.scores):
                label = raw.replace(' ','').replace('.',',')
                if score>=.90 and accepted(field,label,stored):
                    records.append(dict(zip(COLUMNS,[path.name,n,field,box,'train',label,label,'ocr+db'])))
    names = sorted({r['file'] for r in records})
    if len(names)<2:
        raise ValueError('Для независимой проверки нужны минимум две распознанные ведомости')
    holdout = set(names[::5])
    for r in records:
        if r['file'] in holdout:
            r['split']='test'
    save_index(records)
    report(len(files),len(files),'Сбор завершён',samples=len(records),skipped=skipped)
    return records
