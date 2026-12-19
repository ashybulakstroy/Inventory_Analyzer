"""Local inventory image index, pending files and transactional assembly."""
import hashlib
import json
import logging
import shutil
from contextlib import closing
from functools import lru_cache
from pathlib import Path
from threading import RLock

import cv2
import numpy as np
from fastapi import APIRouter, HTTPException

from app.catalog import Catalog
from app.database.db import ROOT, db, upsert_product
from app.documents.assembly import assemble, kind, span, progress, fragment_summary

router = APIRouter(prefix='/parts', tags=['web'])
FOLDERS = {k:ROOT/'data'/k for k in ('input','archive','partial')}
EXT = {'.png','.jpg','.jpeg'}
LOCK = RLock()
LOG = logging.getLogger(__name__)


def locate(folder, name):
    if not isinstance(folder,str) or folder not in FOLDERS or not isinstance(name,str) or Path(name).name!=name or Path(name).suffix.lower() not in EXT:
        raise HTTPException(400,'Некорректный источник')
    path = FOLDERS[folder]/name
    if not path.is_file() or path.is_symlink() or path.resolve().parent!=FOLDERS[folder].resolve():
        raise HTTPException(404,'Файл не найден')
    return path


def images(folder):
    return sorted(p for p in FOLDERS[folder].glob('*') if p.is_file() and not p.is_symlink() and p.suffix.lower() in EXT)


@lru_cache(maxsize=2048)
def fingerprint(path,mtime,size):
    return image_identity(path.read_bytes(),path.name)


def image_identity(raw, name=''):
    digest = hashlib.sha256(raw).hexdigest()
    img = cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_UNCHANGED) if raw else None
    if img is None:
        raise ValueError('Повреждённое изображение '+name)
    if img.ndim==2:
        img = cv2.cvtColor(img,cv2.COLOR_GRAY2BGR)
    if img.shape[2]==4 and np.all(img[:,:,3]==np.iinfo(img.dtype).max):
        img = np.ascontiguousarray(img[:,:,:3])
    key = hashlib.sha256(str((img.shape,img.dtype.str)).encode())
    key.update(img)
    return digest,key.hexdigest()


def identity(path):
    st = path.stat()
    return fingerprint(path,st.st_mtime_ns,st.st_size)


def used(c):
    taken = dict(c.execute('SELECT f.pixel,r.number FROM revision_files f JOIN revisions r ON r.id=f.revision_id'))
    # Legacy revisions only have a file digest. Recover the pixel identity
    # even when the original was never moved to the archive.
    old = dict(c.execute('''SELECT r.digest,r.number FROM revisions r
                            WHERE NOT EXISTS (SELECT 1 FROM revision_files f WHERE f.digest=r.digest)'''))
    for folder in ('input','archive','partial'):
        if not old:
            break
        for path in images(folder):
            try:
                digest,pixel = identity(path)
            except (OSError,ValueError,cv2.error):
                continue
            if digest in old:
                taken[pixel] = old.pop(digest)
    return taken


def check_duplicate(c,digest,pixel,taken):
    match = c.execute('SELECT number FROM revisions WHERE digest=?',(digest,)).fetchone()
    if match or pixel in taken:
        number = match[0] if match else taken[pixel]
        raise HTTPException(409,f'Изображение уже импортировано в ведомость №{number}')


def inventory(c,taken=None):
    if taken is None:
        taken = used(c)
    known = {}
    for folder in ('partial','input','archive'):
        for path in images(folder):
            try:
                digest,pixel = identity(path)
            except (OSError,ValueError,cv2.error):
                LOG.warning('Unreadable image %s',path)
                continue
            if pixel in taken or pixel in known:
                continue
            known[pixel] = dict(folder=folder,source=path.name,digest=digest,pixel=pixel)
    return known


def details(payload):
    return {k:payload[k] for k in ('number','date','warehouse','group','shortage','extra','rows','structure') if k in payload}


def partial_documents(c):
    """Read saved metadata only. Archive verifies the image identities before import."""
    taken = {r[0] for r in c.execute('SELECT pixel FROM revision_files')}
    digests = {r[0] for r in c.execute('SELECT digest FROM revisions')}
    docs = {}
    for path in images('partial'):
        sidecar = path.with_suffix('.json')
        if not sidecar.is_file() or sidecar.is_symlink():
            continue
        try:
            data = json.loads(sidecar.read_text('utf8'))
            pixel = data['pixel']
            if data['digest'] in digests or pixel in taken or pixel in docs or pixel!=path.stem or kind(data)=='single':
                continue
            docs[pixel] = dict(details(data),folder='partial',source=path.name,
                               original=data.get('original') or data.get('source') or path.name,
                               digest=data['digest'],pixel=pixel)
        except (OSError,ValueError,KeyError,TypeError,AttributeError):
            LOG.warning('Cannot read fragment metadata %s',sidecar)
    return docs


@router.get('/candidates')
def candidates(source:str, folder:str='input'):
    # Cached clients must never start OCR of unrelated files.
    return []


def copy_once(origin, dest):
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():
        if identity(dest)[0]!=identity(origin)[0]:
            raise ValueError('Конфликт файлов '+dest.name)
        return
    try:
        with origin.open('rb') as src, dest.open('xb') as target:
            shutil.copyfileobj(src,target)
    except FileExistsError:
        raise
    except Exception:
        dest.unlink(missing_ok=True)
        raise


def pending(doc, reason, docs):
    path = locate(doc['folder'],doc['source'])
    dest = FOLDERS['partial']/(doc['pixel']+path.suffix.lower())
    if doc['folder']=='partial':
        dest=path
    copy_once(path,dest)
    info = dict(doc,kind=kind(doc),bounds=span(doc),summary=fragment_summary(doc))
    dest.with_suffix('.json').write_text(json.dumps(info,ensure_ascii=False,default=str),encoding='utf8')
    if doc['folder']=='input':
        path.unlink()
    return dict(ok=True,partial=True,kind=kind(doc),source=dest.name,reason=reason,bounds=span(doc),progress=progress(doc,docs))


def archive_parts(c, chain, result, processing_id):
    archived = []
    originals = []
    for doc in chain:
        path = locate(doc['folder'],doc['source'])
        if identity(path)!=(doc['digest'],doc['pixel']):
            raise HTTPException(409,'Файл изменился. Повторите распознавание.')
        name = doc.get('original',path.name)
        if Path(name).name!=name or Path(name).suffix.lower() not in EXT:
            name=path.name
        dest = FOLDERS['archive']/name
        if ((dest.exists() and identity(dest)[0]!=doc['digest']) or
                c.execute('SELECT 1 FROM revisions WHERE source=?',(name,)).fetchone()):
            dest = dest.with_name(doc['digest']+path.suffix.lower())
        copy_once(path,dest)
        copy_once(dest,ROOT/'data/training/documents/inventory'/dest.name)
        archived.append(dest.name)
        if path!=dest:
            originals.append(path)
    rows = result['rows']
    cur = c.execute('''INSERT INTO revisions(source,digest,number,date,warehouse,group_name,rows)
                       VALUES(?,?,?,?,?,?,?)''',
                    (archived[0],chain[0]['digest'],result['number'],result['date'],result['warehouse'],
                     result['group'],json.dumps(rows,ensure_ascii=False,default=str)))
    for name,doc in zip(archived,chain):
        c.execute('INSERT INTO revision_files VALUES(?,?,?,?,?,?,?)',
                  (doc['digest'],doc['pixel'],name,cur.lastrowid,kind(doc),*span(doc)))
        c.execute('DELETE FROM part_scans WHERE pixel=?',(doc['pixel'],))
    catalog = Catalog(c)
    for row in rows:
        upsert_product(c,row,catalog)
    response = dict(result,ok=True,id=cur.lastrowid,source=archived[0],sources=archived,processing_id=processing_id)
    return json.loads(json.dumps(response,default=str)), originals


def save_part(payload,processing_id):
    folder = payload.get('folder','input')
    with LOCK, closing(db()) as c:
        with c:
            path = locate(folder,payload['source'])
            digest,pixel = identity(path)
            if folder not in ('input','partial'):
                raise HTTPException(400,'Часть должна быть во входящих или ожидающих файлах')
            if (c.execute('SELECT 1 FROM revision_files WHERE pixel=? OR digest=?',(pixel,digest)).fetchone()
                    or c.execute('SELECT 1 FROM revisions WHERE digest=?',(digest,)).fetchone()):
                raise HTTPException(409,'Изображение уже входит в сохранённую ревизию')
            pool = partial_documents(c)
            selected = pool.pop(pixel,None)
            if selected and folder!='partial':
                return dict(ok=True,partial=True,duplicate=True,source=selected['source'],
                            progress=progress(selected,[selected,*pool.values()]),
                            reason='Эта часть уже сохранена. Откройте её из списка ожидающих.')
            current = dict(details(payload),folder=folder,source=path.name,digest=digest,pixel=pixel)
            if folder=='partial':
                if not selected or selected['digest']!=digest:
                    raise HTTPException(409,'Файл изменился или отсутствуют метаданные части.')
                current['original']=selected['original']
            docs = [current,*pool.values()]
            match, reason = assemble(current,docs)
            if not match:
                return pending(current,reason,docs)
            response, originals = archive_parts(c,*match,processing_id)
        for path in originals:
            try:
                path.unlink(missing_ok=True)
                if path.parent==FOLDERS['partial']:
                    path.with_suffix('.json').unlink(missing_ok=True)
            except OSError:
                LOG.exception('Cannot clean up archived file %s',path)
        return response


@router.get('/waiting')
def waiting():
    with LOCK, closing(db()) as c, c:
        docs = partial_documents(c).values()
        return [dict(source=d['source'],label=d['original'],kind=kind(d),bounds=span(d))
                for d in docs]


@router.get('/waiting/{name}')
def reopen(name:str):
    with LOCK, closing(db()) as c, c:
        path = locate('partial',name)
        docs = partial_documents(c)
        doc = docs.get(path.stem)
        if not doc or doc['source']!=name:
            raise HTTPException(404,'Метаданные части не найдены')
        return dict(details(doc),progress=progress(doc,docs.values()))
