from pathlib import Path
from fastapi import APIRouter
from app.database.db import ROOT
router=APIRouter(prefix='/reporting', tags=['reporting'])
REPORTS=ROOT/'reports'; REPORTS.mkdir(parents=True,exist_ok=True)

@router.get('/list')
def list_reports():
    return sorted(p.name for p in REPORTS.iterdir() if p.is_file())
