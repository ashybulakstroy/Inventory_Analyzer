from pathlib import Path
import json,hashlib,sqlite3,base64,time
from datetime import date
from uuid import uuid4
from fastapi import APIRouter,HTTPException
from fastapi.responses import FileResponse
from app.core import validate,summary,analyze,number
from app.database.db import db, ROOT, upsert_product
INPUT=ROOT/'data/input'
router=APIRouter(prefix='/web', tags=['web'])

@router.get('/images')
def images(): return sorted(p.name for p in INPUT.iterdir() if p.suffix.lower() in {'.jpeg','.jpg','.png'})

def source(name):
    names=images()
    if name not in names: raise HTTPException(404,'Файл не найден')
    return INPUT/name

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
    (INPUT/name).write_bytes(raw)
    return {'ok':True,'source':name}

@router.post('/import')
def import_revision(payload:dict):
    try:
        p=source(payload['source']); rows=validate(payload['rows']); day=date.fromisoformat(payload['date']).isoformat()
        if not rows or not all(str(payload[k]).strip() for k in ('number','warehouse','group')): raise ValueError('Заполните реквизиты и строки')
        for k in ('shortage','extra'):
            if number(payload[k])!=number(summary(rows)[k]): raise ValueError('Не совпадает итог '+k)
        digest=hashlib.sha256(p.read_bytes()).hexdigest()
        with db() as c:
            cur=c.execute('INSERT INTO revisions(source,digest,number,date,warehouse,group_name,rows) VALUES(?,?,?,?,?,?,?)',
                (p.name,digest,payload['number'],day,payload['warehouse'],payload['group'],json.dumps(rows,default=str,ensure_ascii=False)))
            rev_id=cur.lastrowid
            for r in rows: upsert_product(c, r)
        data={'ok':True,'id':rev_id,'source':p.name,'number':payload['number'],'date':day,'warehouse':payload['warehouse'],'group':payload['group'],
              'summary':summary(rows),'rows':rows}
        return json.loads(json.dumps(data,default=str,ensure_ascii=False))
    except sqlite3.IntegrityError:
        raise HTTPException(400,'Дубликат: этот документ (файл или содержимое) уже был импортирован')
    except (ValueError,KeyError,ArithmeticError,TypeError) as e:
        raise HTTPException(400,str(e))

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
