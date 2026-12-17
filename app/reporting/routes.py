from datetime import date
from decimal import Decimal
import json
from fastapi import APIRouter, HTTPException
from app.analytics.routes import revision_outcome
from app.core import validate
from app.database.db import ROOT, db

router=APIRouter(prefix='/reporting', tags=['reporting'])
REPORTS=ROOT/'reports'; REPORTS.mkdir(parents=True,exist_ok=True)
MONTH_NAMES=('Январь','Февраль','Март','Апрель','Май','Июнь','Июль','Август','Сентябрь','Октябрь','Ноябрь','Декабрь')

@router.get('/list')
def list_reports():
    return sorted(p.name for p in REPORTS.iterdir() if p.is_file())

def _parse_period_date(value, label):
    if value is None or str(value).strip()=='':
        return None
    try:
        return date.fromisoformat(str(value).strip())
    except ValueError:
        raise ValueError(f'Некорректная дата: {label}')

def _month_label(month_key):
    year,month=month_key.split('-')
    return f'{MONTH_NAMES[int(month)-1]} {year}'

def _new_month_bucket(month_key):
    return {
        'month':month_key,'label':_month_label(month_key),
        'revisions':0,'positions':0,'discrepancies':0,
        'shortage_positions':0,'extra_positions':0,
        'qty':Decimal(0),'goods_sum':Decimal(0),
        'shortage':Decimal(0),'extra':Decimal(0),'result':Decimal(0),
    }

def _serialize_bucket(bucket):
    return {
        'month':bucket.get('month'),'label':bucket.get('label'),
        'revisions':bucket['revisions'],'positions':bucket['positions'],
        'discrepancies':bucket['discrepancies'],
        'shortage_positions':bucket['shortage_positions'],'extra_positions':bucket['extra_positions'],
        'qty':str(bucket['qty']),'goods_sum':str(bucket['goods_sum']),
        'shortage':str(bucket['shortage']),'extra':str(bucket['extra']),
        'result':str(bucket['result']),
        'status':revision_outcome(bucket['shortage'],bucket['extra'])[1],
    }

def build_warehouse_month_report(revisions, warehouse, date_from=None, date_to=None):
    """Monthly totals for one warehouse within an inclusive date period.

    revisions: iterable of dicts with keys warehouse, date, rows.
    Returns months with data (ascending) and overall totals.
    """
    warehouse_name=str(warehouse or '').strip()
    if not warehouse_name:
        raise ValueError('Выберите склад')
    start=_parse_period_date(date_from,'начало периода')
    end=_parse_period_date(date_to,'конец периода')
    if start and end and start>end:
        raise ValueError('Начало периода не может быть позже конца периода')
    months={}
    for rev in revisions:
        if str(rev.get('warehouse') or '').strip()!=warehouse_name:
            continue
        raw_date=str(rev.get('date') or '')[:10]
        try:
            rev_date=date.fromisoformat(raw_date)
        except ValueError:
            continue
        if start and rev_date<start:
            continue
        if end and rev_date>end:
            continue
        month_key=raw_date[:7]
        bucket=months.get(month_key)
        if bucket is None:
            bucket=_new_month_bucket(month_key); months[month_key]=bucket
        try:
            rows=validate(json.loads(rev.get('rows') or '[]'))
        except Exception:
            rows=[]
        goods=sum((r['actual']*r['price'] for r in rows),Decimal(0))
        qty=sum((r['actual'] for r in rows),Decimal(0))
        shortage=sum((-r['amount'] for r in rows if r['amount']<0),Decimal(0))
        extra=sum((r['amount'] for r in rows if r['amount']>0),Decimal(0))
        bucket['revisions']+=1
        bucket['positions']+=len(rows)
        bucket['discrepancies']+=sum(1 for r in rows if r['diff']!=0)
        bucket['shortage_positions']+=sum(1 for r in rows if r['diff']<0)
        bucket['extra_positions']+=sum(1 for r in rows if r['diff']>0)
        bucket['qty']+=qty
        bucket['goods_sum']+=goods
        bucket['shortage']+=shortage
        bucket['extra']+=extra
    ordered=[months[k] for k in sorted(months)]
    for bucket in ordered:
        bucket['result']=bucket['extra']-bucket['shortage']
    totals={
        'month':None,'label':None,
        'revisions':sum((b['revisions'] for b in ordered),0),
        'positions':sum((b['positions'] for b in ordered),0),
        'discrepancies':sum((b['discrepancies'] for b in ordered),0),
        'shortage_positions':sum((b['shortage_positions'] for b in ordered),0),
        'extra_positions':sum((b['extra_positions'] for b in ordered),0),
        'qty':sum((b['qty'] for b in ordered),Decimal(0)),
        'goods_sum':sum((b['goods_sum'] for b in ordered),Decimal(0)),
        'shortage':sum((b['shortage'] for b in ordered),Decimal(0)),
        'extra':sum((b['extra'] for b in ordered),Decimal(0)),
        'result':sum((b['extra']-b['shortage'] for b in ordered),Decimal(0)),
    }
    return {
        'warehouse':warehouse_name,
        'date_from':start.isoformat() if start else None,
        'date_to':end.isoformat() if end else None,
        'months':[_serialize_bucket(b) for b in ordered],
        'totals':_serialize_bucket(totals),
    }

@router.get('/warehouses')
def report_warehouses():
    """Warehouses available for reports with revision counts and date bounds."""
    with db() as c:
        revisions=list(c.execute('SELECT warehouse,date FROM revisions ORDER BY date ASC,id ASC'))
    items={}
    for rev in revisions:
        warehouse=str(rev['warehouse'] or '').strip()
        if not warehouse:
            continue
        day=str(rev['date'] or '')[:10]
        item=items.setdefault(warehouse,{'warehouse':warehouse,'revisions':0,'date_min':None,'date_max':None})
        item['revisions']+=1
        if day:
            if item['date_min'] is None or day<item['date_min']:
                item['date_min']=day
            if item['date_max'] is None or day>item['date_max']:
                item['date_max']=day
    return {'warehouses':[items[k] for k in sorted(items,key=str.lower)]}

@router.get('/warehouse-monthly')
def warehouse_monthly(warehouse:str='', date_from:str='', date_to:str=''):
    """Report "Warehouse and Month": monthly totals for a warehouse over a period."""
    try:
        with db() as c:
            revisions=[dict(r) for r in c.execute('SELECT * FROM revisions ORDER BY date ASC,id ASC')]
        return build_warehouse_month_report(revisions,warehouse,date_from or None,date_to or None)
    except ValueError as e:
        raise HTTPException(400,str(e))
