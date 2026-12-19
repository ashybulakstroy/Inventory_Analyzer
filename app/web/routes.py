from contextlib import closing
from app.catalog import Catalog
from app.documents.assembly import kind
from . import parts
from pathlib import Path
import json,hashlib,sqlite3,base64,time
from datetime import date
from uuid import uuid4
from fastapi import APIRouter,HTTPException
from fastapi.responses import FileResponse
from app.core import validate,summary,analyze,number
from app.database.db import db, ROOT, upsert_product
INPUT=ROOT/'data/input'
ARCHIVE=ROOT/'data/archive'
router=APIRouter(prefix='/web', tags=['web'])

router.include_router(parts.router)

@router.get('/images')
def images():
    with parts.LOCK, closing(db()) as c, c:
        return [item['source'] for item in parts.inventory(c).values() if item['folder']=='input']

def source(name):
    for folder in ('input','archive','partial'):
        if isinstance(name,str) and Path(name).name==name and (parts.FOLDERS[folder]/name).is_file():
            return parts.locate(folder,name)
    raise HTTPException(404,'Файл не найден')

def archive_file(name):
    import shutil
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    src=INPUT/name
    if not src.is_file():
        # already archived?
        if (ARCHIVE/name).is_file():
            return ARCHIVE/name
        raise HTTPException(404,'Файл не найден')
    dst=ARCHIVE/name
    if dst.exists():
        stem=dst.stem; suf=dst.suffix
        i=1
        while True:
            cand=ARCHIVE/f'{stem}_{i}{suf}'
            if not cand.exists():
                dst=cand; break
            i+=1
    shutil.move(str(src), str(dst))
    return dst

@router.get('/image/{name}')
def image(name:str): return FileResponse(source(name))

@router.post('/upload')
def upload_image(payload:dict):
    data=payload.get('data','')
    if not isinstance(data,str) or not data.strip(): raise HTTPException(400,'Нет изображения')
    ext='.png'
    if data.startswith('data:'):
        header,_,data=data.partition(',')
        if 'image/jpeg' in header or 'image/jpg' in header: ext='.jpg'
    try:
        raw=base64.b64decode(data, validate=True)
    except Exception:
        raise HTTPException(400,'Некорректное изображение')
    if not raw: raise HTTPException(400,'Пустое изображение')
    if len(raw) > 30*1024*1024: raise HTTPException(400,'Изображение слишком большое')
    INPUT.mkdir(parents=True, exist_ok=True)
    name=f'clipboard_{time.strftime("%Y%m%d_%H%M%S")}_{uuid4().hex[:6]}{ext}'
    try:
        digest,pixel=parts.image_identity(raw)
    except (ValueError,parts.cv2.error) as exc:
        raise HTTPException(400,'Не удалось декодировать изображение') from exc
    with parts.LOCK, closing(db()) as c, c:
        if pixel in parts.used(c) or c.execute('SELECT 1 FROM revisions WHERE digest=?',(digest,)).fetchone():
            raise HTTPException(409,'Изображение уже входит в сохранённую ревизию')
        existing=parts.inventory(c).get(pixel)
        if existing and existing['folder'] in ('input','partial'):
            return dict(ok=True,duplicate=True,source=existing['source'],folder=existing['folder'])
        with (INPUT/name).open('xb') as target:
            target.write(raw)
    return {'ok':True,'source':name}

@router.post('/import')
def import_revision(payload:dict):
    import uuid
    processing_id = (payload.get('processing_id') if isinstance(payload, dict) else None) or uuid.uuid4().hex
    try:
        if kind(payload)!='single':
            return parts.save_part(payload,processing_id)
        p=parts.locate('input',payload['source'])
        rows=validate(payload['rows'])
        day=date.fromisoformat(payload['date']).isoformat()
        if not rows or not all(str(payload[k]).strip() for k in ('number','warehouse','group')): raise ValueError('Заполните реквизиты и строки')
        for k in ('shortage','extra'):
            if number(payload[k])!=number(summary(rows)[k]): raise ValueError('Не совпадает итог '+k)
        digest,pixel=parts.identity(p)
        with parts.LOCK, closing(db()) as c, c:
            if pixel in parts.used(c):
                raise HTTPException(409,'Изображение уже входит в сохранённую ревизию')
            cur=c.execute('INSERT INTO revisions(source,digest,number,date,warehouse,group_name,rows) VALUES(?,?,?,?,?,?,?)',
                (p.name,digest,payload['number'],day,payload['warehouse'],payload['group'],json.dumps(rows,default=str,ensure_ascii=False)))
            rev_id=cur.lastrowid
            c.execute("INSERT INTO revision_files VALUES(?,?,?,?,?,?,?)",
                      (digest,pixel,p.name,rev_id,'single',1,len(rows)))
            catalog = Catalog(c)
            for r in rows: upsert_product(c, r, catalog)
        training_type=str(payload.get('document_type') or 'inventory').strip() or 'inventory'
        try:
            archived=archive_file(p.name)
        except Exception:
            archived=p
        # Lazily build training datasets: store a copy per document type (best-effort).
        try:
            import shutil
            tdir=ROOT/'data'/'training'/'documents'/training_type
            tdir.mkdir(parents=True, exist_ok=True)
            tdst=tdir/archived.name
            if not tdst.exists():
                shutil.copy2(str(archived), str(tdst))
        except Exception:
            pass
        data={'ok':True,'id':rev_id,'processing_id':processing_id,'source':p.name,'number':payload['number'],'date':day,'warehouse':payload['warehouse'],'group':payload['group'],
              'summary':summary(rows),'rows':rows}
        return json.loads(json.dumps(data,default=str,ensure_ascii=False))
    except sqlite3.IntegrityError as e:
        case_id = None
        try:
            from app.cases import add_case, collect_debug_info
            case = add_case(file=payload.get('source'), reason='duplicate document', debug=collect_debug_info(e, stage='import', payload=payload), stage='import', case_id=processing_id)
            case_id = case.id
        except Exception:
            pass
        detail = 'Дубликат: этот документ (файл или содержимое) уже был импортирован'
        if case_id:
            detail = f'{detail} (кейс {case_id})'
        raise HTTPException(400, detail)
    except (ValueError,KeyError,ArithmeticError,TypeError) as e:
        case_id = None
        try:
            from app.cases import add_case, collect_debug_info
            case = add_case(file=payload.get('source'), reason=str(e), debug=collect_debug_info(e, stage='import', payload=payload), stage='import', case_id=processing_id)
            case_id = case.id
        except Exception:
            pass
        detail = str(e)
        if case_id:
            detail = f'{detail} (кейс {case_id})'
        raise HTTPException(400, detail)

@router.get('/revisions')
def revisions():
    with db() as c: return [dict(r) for r in c.execute('SELECT id,source,number,date,warehouse,group_name FROM revisions ORDER BY date DESC,id DESC')]

@router.get('/products')
def products(q:str=''):
    with db() as c:
        items=[dict(r) for r in c.execute('SELECT id,name,name_upper,sku,barcode,price,updated_at FROM products ORDER BY name')]
    qq=q.strip().upper()
    if qq:
        items=[p for p in items if qq in (' '.join(str(p.get(k,'') or '') for k in ('name_upper','sku','barcode'))).upper()]
    return items


@router.post('/match-products')
def match_products(rows: list[dict]):
    with db() as c:
        catalog = Catalog(c)
    results = []
    for row in rows:
        status, pid, changes = catalog.match(row)
        results.append(dict(status=status, product_id=pid, changes=changes))
    return results
