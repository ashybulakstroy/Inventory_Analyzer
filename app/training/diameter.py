"""Small glyph classifier and reviewed OCR examples."""
import base64
import io
import json
import logging
import random
import sqlite3
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from threading import Lock
from time import monotonic

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch import nn
from .control import EarlyStopping, partition, fingerprint

ROOT = Path(__file__).resolve().parents[2] / 'data/training/diameter'
MODEL = ROOT / 'diameter.pt'
LABELS = ('Ø', '0', 'О', '2', '8', 'Ф', '6', 'другое')
LOCK = Lock()
WEIGHTS = Lock()
STATUS_LOCK = Lock()
_status = {'state': 'idle'}


def training_status():
    with STATUS_LOCK:
        data = _status.copy()
    if data['state']=='idle' and (ROOT/'last_run.json').is_file():
        return json.loads((ROOT/'last_run.json').read_text('utf8'))
    if data['state'] != 'idle':
        data['seconds'] = int(data.pop('ended', monotonic()) - data.pop('started'))
    return data


def _progress(percent, stage, detail=''):
    with STATUS_LOCK:
        _status.update(percent=int(percent), stage=stage, detail=detail)


@contextmanager
def database():
    ROOT.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(ROOT / 'examples.sqlite3', timeout=10)
    c.row_factory = sqlite3.Row
    try:
        with c:
            c.execute("""CREATE TABLE IF NOT EXISTS samples(
                id INTEGER PRIMARY KEY, case_id TEXT, source TEXT, raw TEXT,
                result TEXT, score REAL, glyph BLOB, line BLOB, label TEXT,
                created TEXT DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(case_id, raw, glyph, line))""")
            yield c
    finally:
        c.close()


def record(case_id, source, raw, result, score, glyph, line):
    def png(a):
        return cv2.imencode('.png', a)[1].tobytes()
    with database() as c:
        c.execute("""INSERT OR IGNORE INTO samples
            (case_id,source,raw,result,score,glyph,line) VALUES(?,?,?,?,?,?,?)""",
                  (case_id, source, raw, result, score, png(glyph), png(line)))


def samples(case_id='', offset=0, unmarked=False):
    with database() as c:
        pending = [r[0] for r in c.execute("""SELECT id FROM samples
            WHERE (?='' OR case_id=?) AND label IS NULL AND score>=0""", (case_id,case_id))]
        rows = c.execute("""SELECT * FROM samples WHERE (?='' OR case_id=?)
            AND (NOT ? OR (label IS NULL AND score>=0))
            ORDER BY id DESC LIMIT 31 OFFSET ?""", (case_id, case_id, unmarked, offset))
        items = [dict(r, **{k:base64.b64encode(r[k]).decode() for k in ('glyph','line')})
                 for r in rows]
        count, reviewed = c.execute('SELECT count(*),count(label) FROM samples').fetchone()
    return dict(items=items[:30], more=len(items)>30, pending=pending,
                count=count, reviewed=reviewed, labels=LABELS, ready=MODEL.exists())


def network():
    return nn.Sequential(nn.Conv2d(1, 12, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                         nn.Conv2d(12, 24, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                         nn.Flatten(), nn.Linear(24*5*5, 64), nn.ReLU(), nn.Linear(64, len(LABELS)))


def prepare(im):
    return cv2.resize(255-im, (20,20), interpolation=cv2.INTER_AREA).astype('float32') / 255


@lru_cache(maxsize=1)
def load(path, stamp):
    model = network()
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    return model.eval()


@torch.inference_mode()
def probability(glyph):
    with WEIGHTS:
        if not MODEL.exists():
            return 0.
        model = load(MODEL, MODEL.stat().st_mtime_ns)
    return float(model(torch.from_numpy(prepare(glyph))[None,None]).softmax(1)[0,0])


def synthetic(n, seed, fonts):
    rng = random.Random(seed)
    noise = np.random.default_rng(seed)
    chars = ['Øø', '0', 'ОOоo', '2', '8', 'Фф', '6', '134579ДВРСЕАБЮ@%/']
    for i in range(n):
        label = i % len(chars)
        font = rng.choice(fonts)
        ch = rng.choice(chars[label])
        image = Image.new('L', (100,100), 255)
        draw = ImageDraw.Draw(image)
        draw.text((10,0), ch, font=font, fill=0)
        a = np.array(image)
        y,x = np.where(a<150)
        a = a[y.min():y.max()+1,x.min():x.max()+1]
        h = rng.randint(7,19)
        w = max(4,round(h*a.shape[1]/a.shape[0]*rng.uniform(.92,1.09)))
        a = cv2.resize(a,(w,h),interpolation=cv2.INTER_AREA)
        a = cv2.copyMakeBorder(a,2,2,2,2,cv2.BORDER_CONSTANT,value=255)
        a = cv2.GaussianBlur(a,(3,3),rng.uniform(.12,.65))
        a = cv2.resize(a,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC)
        a = np.clip(a.astype(float)+noise.normal(0,6,a.shape),0,255).astype('uint8')
        a = a[4+rng.randint(-1,1):-4+rng.randint(-1,1),4+rng.randint(-1,1):-4+rng.randint(-1,1)]
        yield prepare(a),label


def train():
    if not LOCK.acquire(False):
        raise RuntimeError('Обучение уже идёт')
    try:
        with STATUS_LOCK:
            _status.clear()
            _status.update(state='running', started=monotonic(), percent=0,
                           stage='Подготовка шрифтов', detail='')
        result = _train()
        with STATUS_LOCK:
            _status.update(state='done', ended=monotonic(), percent=100,
                           stage='Модель подключена' if result.get('deployed',True) else 'Рабочие веса не изменены',
                           result=result)
        if 'curve' in result:
            try:
                (ROOT/'last_run.json').write_text(json.dumps(training_status(),ensure_ascii=False),'utf8')
            except OSError:
                logging.exception('Cannot save diameter training statistics')
        return result
    except Exception as exc:
        with STATUS_LOCK:
            _status.update(state='error', ended=monotonic(), stage='Обучение остановлено',
                           detail=str(exc))
        raise
    finally:
        LOCK.release()


def _train():
    torch.set_num_threads(3)
    fonts = []
    for name in ('arial.ttf','arialbd.ttf','calibri.ttf','tahoma.ttf','verdana.ttf',
                 'segoeui.ttf','times.ttf','DejaVuSans.ttf','LiberationSans-Regular.ttf'):
        try:
            fonts.append(ImageFont.truetype(name, 54))
        except OSError:
            continue
    if len(fonts)<2:
        raise RuntimeError('Не найдены шрифты для обучения')
    def generate(n, seed, faces, start, span, stage):
        rows = []
        for i, sample in enumerate(synthetic(n, seed, faces), 1):
            rows.append(sample)
            if i == 1 or i % 100 == 0:
                _progress(start + span*i/n, stage, f'Создано примеров {i} из {n}')
        return rows
    data = generate(4800, 40, fonts[:-1], 0, 20, 'Подготовка обучающих примеров')
    test = generate(800, 41, fonts[-1:], 20, 4, 'Подготовка контрольных примеров')
    _progress(24, 'Загрузка размеченных фрагментов')
    with database() as c:
        reviewed = list(c.execute('SELECT DISTINCT glyph,label FROM samples WHERE label IS NOT NULL'))
    real_train, real_val, real_test = partition(
        ((prepare(cv2.imdecode(np.frombuffer(blob,np.uint8),0)),LABELS.index(label))
         for blob,label in reviewed), allow_single=True)
    # Keep the original 800 synthetic checks out of checkpoint selection.
    validation = list(synthetic(400, 42, fonts[:-1]))
    reserved = {fingerprint(a) for a,_ in test + real_test}
    validation = [(a,b) for a,b in validation+real_val if fingerprint(a) not in reserved]
    reserved.update(fingerprint(a) for a,_ in validation)
    data = [(a,b) for a,b in data if fingerprint(a) not in reserved]
    data.extend(real_train*10)
    def tensors(rows):
        x,y = zip(*rows)
        return torch.from_numpy(np.stack(x))[:,None], torch.tensor(y)
    _progress(25, 'Подготовка сети', f'Уникальных размеченных примеров {len(reviewed)}')
    x,y = tensors(data)
    vx,vy = tensors(validation)
    tx,ty = tensors(test)
    model = network()
    optimizer = torch.optim.Adam(model.parameters(),lr=.003)
    control = EarlyStopping(model,optimizer)
    epochs = 12
    for epoch in range(epochs):
        model.train()
        total_loss = 0.
        batches = torch.randperm(len(y)).split(96)
        for batch, ids in enumerate(batches, 1):
            loss = nn.functional.cross_entropy(model(x[ids]),y[ids])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()*len(ids)
            _progress(25 + 70*(epoch + batch/len(batches))/epochs,
                      f'Обучение Ø · эпоха {epoch+1} из {epochs}',
                      f'Пакет {batch} из {len(batches)} · примеров за эпоху {len(y)}')
        with torch.no_grad():
            logits = model.eval()(vx)
            stop = control.step(total_loss/len(y),nn.functional.cross_entropy(logits,vy).item(),
                                (logits.argmax(1)==vy).float().mean().item())
        with STATUS_LOCK:
            _status.update(control.stats())
        if stop:
            break
    control.restore()
    _progress(96, 'Проверка модели', '100 знаков Ø и 700 других символов')
    @torch.inference_mode()
    def score(net, images, labels):
        positive = net.eval()(images).softmax(1)[:,0] >= .97
        return dict(found=int((positive & (labels==0)).sum()),
                    false_positive=int((positive & (labels!=0)).sum()),
                    total=int((labels==0).sum()),negatives=int((labels!=0).sum()))

    def evaluate(net):
        result = score(net,tx,ty)
        if real_test:
            result['real'] = score(net,*tensors(real_test))
        return result

    candidate = evaluate(model)
    previous = evaluate(load(MODEL,MODEL.stat().st_mtime_ns)) if MODEL.exists() else None
    reason = rejection(candidate, previous)
    metrics = dict(**candidate, reviewed=len(real_train), validation=len(real_val),
                   previous=previous, deployed=not reason, reason=reason, **control.stats())
    _progress(99, 'Сохранение лучшей эпохи')
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    (ROOT/'candidate.pt').write_bytes(buffer.getvalue())
    if reason:
        return metrics
    with WEIGHTS:
        if MODEL.exists():
            MODEL.with_suffix('.previous.pt').write_bytes(MODEL.read_bytes())
        MODEL.write_bytes(buffer.getvalue())
        load.cache_clear()
    return metrics


def rejection(candidate, previous):
    if candidate['found']<90 or candidate['false_positive']:
        return 'Не пройден порог проверки Ø (минимум 90 из 100, без ложных замен).'
    if previous:
        pairs = [(candidate,previous)]
        if 'real' in candidate:
            pairs.append((candidate['real'],previous['real']))
        if any(new['found']<old['found'] or new['false_positive']>old['false_positive']
               for new,old in pairs):
            return 'Больше пропусков Ø или ложных замен по сравнению с рабочей моделью.'
    return ''
