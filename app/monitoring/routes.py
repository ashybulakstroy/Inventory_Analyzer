from fastapi import APIRouter
from app.database.db import db
router=APIRouter(prefix='/monitoring', tags=['monitoring'])

@router.get('/health')
def health():
    with db() as c:
        n=c.execute('SELECT COUNT(*) c FROM revisions').fetchone()['c']
    return {'status':'ok','revisions':n}
