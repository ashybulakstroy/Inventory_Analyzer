from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter, HTTPException

from .trainer import train_cnn
from .dataset import build_dataset

router = APIRouter(prefix="/training", tags=["training"])


@router.get('/digits/errors')
def digit_errors(model: str, offset: int = 0):
    import base64
    import re
    import cv2
    from .archive import ARCHIVE, INDEX, read_index
    from .train_digits import RESULTS

    if not re.fullmatch(r'digits_[0-9]{8}_[0-9]{6}_[a-f0-9]{5}\.pt',model):
        raise HTTPException(400,'Некорректная версия модели')
    report=RESULTS/(model[:-3]+'.csv')
    if not report.is_file():
        raise HTTPException(404,'Отчёт для этой версии не найден')
    errors=[r for r in read_index(report) if r['cnn']!=r['label']]
    offset=max(0,offset)
    items=errors[offset:offset+20]
    # Older reports did not store crop coordinates.
    def key(r):
        return (r['file'],r['row'],r['field'],r['label'])
    boxes={key(r):r['box'] for r in read_index(INDEX)} if any('box' not in r for r in items) else {}
    images={}
    for row in items:
        name=row['file']
        path=(ARCHIVE/name).resolve()
        if path.parent!=ARCHIVE.resolve() or not path.is_file():
            continue
        if name not in images:
            images[name]=cv2.imread(str(path),0)
        image=images[name]
        coords=(row.get('box') or boxes.get(key(row),'')).split()
        if image is None or len(coords)!=4 or not all(c.isdecimal() for c in coords):
            continue
        x,y,r,b=map(int,coords)
        if 0<=x<r<=image.shape[1] and 0<=y<b<=image.shape[0]:
            ok,png=cv2.imencode('.png',image[y:b,x:r])
            if ok:
                row['image']='data:image/png;base64,'+base64.b64encode(png).decode()
    return dict(total=len(errors),items=items)


@router.get('/diameter')
def diameter_samples(case_id: str = '', offset: int = 0, unmarked: bool = False):
    from .diameter import samples
    return samples(case_id.strip(), max(0, offset), unmarked)


@router.post('/diameter/bulk')
def diameter_bulk(ids: list[int], label: str, case_id: str = ''):
    from .diameter import LABELS, database
    if label not in LABELS or not ids:
        raise HTTPException(400, 'Выберите класс и фрагменты')
    case_id = case_id.strip()
    with database() as c:
        updated = c.executemany("""UPDATE samples SET label=?
            WHERE id=? AND label IS NULL AND score>=0 AND (?='' OR case_id=?)""",
            ((label, key, case_id, case_id) for key in set(ids))).rowcount
    return {'updated': updated}


@router.post('/diameter/label/{sample_id}')
def diameter_label(sample_id: int, label: str):
    from .diameter import LABELS, database
    if label and label not in LABELS:
        raise HTTPException(400, 'Неизвестный символ')
    with database() as c:
        if not c.execute('UPDATE samples SET label=? WHERE id=? AND score>=0', (label or None, sample_id)).rowcount:
            raise HTTPException(404, 'Фрагмент не найден')
    return {'ok': True}


@router.get('/diameter/progress')
def diameter_progress():
    from .diameter import training_status
    return training_status()


@router.post('/diameter/train')
def train_diameter():
    from .diameter import train
    try:
        return train()
    except RuntimeError as e:
        raise HTTPException(409, str(e)) from e


@router.get("/types")
def training_types():
    from app.documents.registry import DocumentTypeRegistry

    return DocumentTypeRegistry.names()


@router.post("/train")
def training_train(payload: Dict[str, Any]):
    data_dir = payload.get("data_dir")
    if not data_dir:
        raise HTTPException(400, "data_dir is required")
    try:
        return train_cnn(
            data_dir=data_dir,
            epochs=int(payload.get("epochs", 5)),
            batch_size=int(payload.get("batch_size", 8)),
            lr=float(payload.get("lr", 0.01)),
            size=tuple(payload.get("size", [64, 64])),
            model_path=payload.get("model_path"),
            document_types=payload.get("document_types"),
        )
    except Exception as e:
        raise HTTPException(400, str(e))


@router.post("/dataset/inspect")
def training_inspect(payload: Dict[str, Any]):
    data_dir = payload.get("data_dir")
    if not data_dir:
        raise HTTPException(400, "data_dir is required")
    try:
        X, y, names = build_dataset(data_dir, size=tuple(payload.get("size", [64, 64])))
        return {"classes": names, "samples": int(len(y)), "shape": list(X.shape)}
    except Exception as e:
        raise HTTPException(400, str(e))


@router.get('/status')
def dashboard_status(network: str | None = None):
    from .manager import status
    return status(network)


@router.post('/jobs/{network}/{action}')
def start_training_job(network: str, action: str, epochs: int = 24, base: str | None = None):
    from .manager import start
    try:
        return start(network, action, epochs, base=base)
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
