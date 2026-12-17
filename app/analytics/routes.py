import json
from urllib.parse import quote
from decimal import Decimal
from fastapi import APIRouter
from app.core import validate,summary,analyze
from app.database.db import db
from datetime import date
router=APIRouter(prefix='/analytics', tags=['analytics'])

def _norm(v):
    return ' '.join(str(v or '').split())

def _uniq(rows, key):
    out=[]
    for r in rows:
        v=r.get(key,'')
        if v and v not in out: out.append(v)
    return out

def _group_by_keys(items, keys):
    n=len(items)
    parent=list(range(n))
    def find(x):
        while parent[x]!=x:
            parent[x]=parent[parent[x]]; x=parent[x]
        return x
    def union(a,b):
        ra,rb=find(a),find(b)
        if ra!=rb: parent[rb]=ra
    seen={}
    for i,item in enumerate(items):
        for k in keys:
            v=str(item.get(k,'') or '').strip()
            if not v: continue
            if k=='name_upper' or k=='sku_upper': v=v.upper()
            if k=='barcode': v=''.join(ch for ch in v if ch.isdigit())
            if not v: continue
            key=(k,v)
            if key in seen: union(i,seen[key])
            else: seen[key]=i
    groups={}
    for i,item in enumerate(items):
        groups.setdefault(find(i),[]).append(item)
    return list(groups.values())

@router.get('/summary')
def analytics_summary(revision_id:int|None=None,q:str='',warehouse:str=''):
    rows=[]
    with db() as c:
        for rev in c.execute('SELECT * FROM revisions ORDER BY date DESC,id DESC'):
            if revision_id is not None and rev['id']!=revision_id: continue
            if warehouse and rev['warehouse']!=warehouse: continue
            for r in validate(json.loads(rev['rows'])):
                if q.upper() not in (' '.join(str(r.get(k,'')) for k in ('name_upper','sku','barcode'))).upper(): continue
                rows.append(dict(r,revision_id=rev['id'],revision_number=rev['number'],warehouse=rev['warehouse'],group=rev['group_name'],date=rev['date']))
    return json.loads(json.dumps({'summary':summary(rows),'rows':rows,**analyze(rows)},default=str))

@router.get('/revisions')
def analytics_revisions():
    items=[]
    totals={'revisions':0,'positions':0,'qty':Decimal(0),'goods_sum':Decimal(0),'shortage':Decimal(0),'extra':Decimal(0),'discrepancies':0,'shortage_positions':0,'extra_positions':0}
    with db() as c:
        revisions=list(c.execute('SELECT * FROM revisions ORDER BY date DESC,id DESC'))
    for rev in revisions:
        try:
            rows=validate(json.loads(rev['rows'] or '[]'))
        except Exception:
            rows=[]
        goods=sum((r['actual']*r['price'] for r in rows),Decimal(0))
        qty=sum((r['actual'] for r in rows),Decimal(0))
        shortage=sum((-r['amount'] for r in rows if r['amount']<0),Decimal(0))
        extra=sum((r['amount'] for r in rows if r['amount']>0),Decimal(0))
        positions=len(rows); discrepancies=sum(r['diff']!=0 for r in rows)
        shortage_positions=sum(1 for r in rows if r['diff']<0); extra_positions=sum(1 for r in rows if r['diff']>0)
        result,status=revision_outcome(shortage,extra)
        items.append({
            'id':rev['id'],'source':rev['source'],'number':rev['number'],'date':rev['date'],
            'warehouse':rev['warehouse'],'group':rev['group_name'],
            'positions':positions,'qty':str(qty),'discrepancies':discrepancies,
            'shortage_positions':shortage_positions,'extra_positions':extra_positions,
            'goods_sum':str(goods),'shortage':str(shortage),'extra':str(extra),
            'result':str(result),'status':status,
        })
        totals['revisions']+=1; totals['positions']+=positions; totals['qty']+=qty; totals['discrepancies']+=discrepancies; totals['shortage_positions']+=shortage_positions; totals['extra_positions']+=extra_positions
        totals['goods_sum']+=goods; totals['shortage']+=shortage; totals['extra']+=extra
    return {'revisions':items,'totals':{k:(str(v) if isinstance(v,Decimal) else v) for k,v in totals.items()}}

def revision_outcome(shortage, extra):
    """Net revision result (extra - shortage) and its status for row highlighting."""
    result=extra-shortage
    status='positive' if result>0 else ('negative' if result<0 else 'zero')
    return result,status

@router.get('/product-verify')
def product_verify(q:str=''):
    query=q.strip(); qq=query.upper()
    matched=[]
    with db() as c:
        revisions=list(c.execute('SELECT * FROM revisions ORDER BY date DESC,id DESC'))
        catalog=[dict(r) for r in c.execute('SELECT id,name,name_upper,sku,barcode,price FROM products ORDER BY name')]
    if qq:
        for rev in revisions:
            try: items=json.loads(rev['rows'] or '[]')
            except Exception: items=[]
            for idx,r in enumerate(items):
                name=_norm(r.get('name'))
                name_upper=_norm(r.get('name_upper') or name).upper()
                sku=_norm(r.get('sku'))
                barcode=''.join(ch for ch in _norm(r.get('barcode')) if ch.isdigit())
                if qq not in name_upper and qq not in sku.upper() and qq not in barcode: continue
                matched.append({
                    'revision_id':rev['id'],'number':rev['number'],'date':rev['date'],
                    'warehouse':rev['warehouse'],'row_no':r.get('row_no',''),
                    'name':name,'name_upper':name_upper,'sku':sku,'barcode':barcode,
                    'actual':r.get('actual',''),'book':r.get('book',''),'diff':r.get('diff',''),
                    'price':r.get('price',''),'sku_upper':sku.upper()
                })
    groups=[]
    for gr in _group_by_keys(matched, ['barcode','sku_upper','name_upper']):
        names=[]; names_upper=[]; skus=[]; skus_upper=[]; barcodes=[]
        for r in gr:
            if r['name'] and r['name'] not in names: names.append(r['name'])
            if r['name_upper'] and r['name_upper'] not in names_upper: names_upper.append(r['name_upper'])
            if r['sku'] and r['sku'] not in skus: skus.append(r['sku'])
            if r['sku_upper'] and r['sku_upper'] not in skus_upper: skus_upper.append(r['sku_upper'])
            if r['barcode'] and r['barcode'] not in barcodes: barcodes.append(r['barcode'])
        inconsistent=len(names_upper)>1 or len(skus_upper)>1 or len(barcodes)>1
        rows=[{k:v for k,v in r.items() if k not in ('name_upper','sku_upper')} for r in gr]
        groups.append({
            'inconsistent':inconsistent,'names':names,'skus':skus,'barcodes':barcodes,
            'row_count':len(gr),'revision_count':len(set(r['revision_id'] for r in gr)),
            'rows':rows        })
    groups.sort(key=lambda g:(not g['inconsistent'], -g['row_count']))
    catalog_matches=[]
    if qq:
        for p in catalog:
            hay=' '.join(str(p.get(k,'') or '') for k in ('name_upper','sku','barcode')).upper()
            if qq in hay: catalog_matches.append(p)
    conflicts=[]
    p_items=[dict(p,sku_upper=_norm(p.get('sku')).upper()) for p in catalog]
    for gr in _group_by_keys(p_items, ['barcode','sku_upper','name_upper']):
        if len(gr)<2: continue
        names=[]; skus=[]; barcodes=[]
        for p in gr:
            if p['name'] not in names: names.append(p['name'])
            if (p.get('sku') or '') not in skus: skus.append(p.get('sku') or '')
            if (p.get('barcode') or '') not in barcodes: barcodes.append(p.get('barcode') or '')
        conflicts.append({'ids':[p['id'] for p in gr],'names':names,'skus':skus,'barcodes':barcodes})
    return {'query':query,'groups':groups,'catalog':catalog_matches,'catalog_conflicts':conflicts}

@router.get('/shortages')
def analytics_shortages():
    """Return all shortage positions across revisions (diff < 0), with revision details."""
    items = []
    with db() as c:
        revisions = c.execute('SELECT * FROM revisions ORDER BY date DESC,id DESC').fetchall()
        for rev in revisions:
            try:
                rows = validate(json.loads(rev['rows'] or '[]'))
            except Exception:
                rows = []
            for r in rows:
                try:
                    diff = float(r.get('diff', 0) or 0)
                except Exception:
                    diff = 0.0
                amount = r.get('amount', 0)
                try:
                    amt = float(amount)
                except Exception:
                    amt = 0.0
                if diff >= 0 and amt >= 0:
                    continue
                if diff == 0 and amt == 0:
                    continue
                items.append({
                    'revision_id': rev['id'],
                    'number': rev['number'],
                    'date': rev['date'],
                    'warehouse': rev['warehouse'],
                    'group': rev['group_name'],
                    'row_no': r.get('row_no', ''),
                    'name': r.get('name', ''),
                    'sku': r.get('sku', ''),
                    'actual': r.get('actual', ''),
                    'book': r.get('book', ''),
                    'diff': r.get('diff', ''),
                    'price': r.get('price', ''),
                    'amount': r.get('amount', ''),
                    'link': f'/monitoring?revision={rev["id"]}',
                })
    return {'items': items, 'total': len(items)}

@router.get('/extras')
def analytics_extras():
    """Return all extra positions across revisions (diff > 0), with revision details."""
    items = []
    with db() as c:
        revisions = c.execute('SELECT * FROM revisions ORDER BY date DESC,id DESC').fetchall()
        for rev in revisions:
            try:
                rows = validate(json.loads(rev['rows'] or '[]'))
            except Exception:
                rows = []
            for r in rows:
                try:
                    diff = float(r.get('diff', 0) or 0)
                except Exception:
                    diff = 0.0
                amount = r.get('amount', 0)
                try:
                    amt = float(amount)
                except Exception:
                    amt = 0.0
                if diff <= 0 and amt <= 0:
                    continue
                if diff == 0 and amt == 0:
                    continue
                items.append({
                    'revision_id': rev['id'],
                    'number': rev['number'],
                    'date': rev['date'],
                    'warehouse': rev['warehouse'],
                    'group': rev['group_name'],
                    'row_no': r.get('row_no', ''),
                    'name': r.get('name', ''),
                    'sku': r.get('sku', ''),
                    'actual': r.get('actual', ''),
                    'book': r.get('book', ''),
                    'diff': r.get('diff', ''),
                    'price': r.get('price', ''),
                    'amount': r.get('amount', ''),
                    'link': f'/rev?revision={rev["id"]}&name={quote(r.get("name", ""))}',
                })
    return {'items': items, 'total': len(items)}

@router.get('/overstocks')
def analytics_overstocks():
    """Return all rows from all revisions where the discrepancy (diff) is non-zero."""
    items = []
    with db() as c:
        revisions = c.execute('SELECT * FROM revisions ORDER BY date DESC,id DESC').fetchall()
        for rev in revisions:
            try:
                rows = validate(json.loads(rev['rows'] or '[]'))
            except Exception:
                rows = []
            if not rows:
                continue
            for r in rows:
                try:
                    diff = float(r.get('diff', 0) or 0)
                except (TypeError, ValueError):
                    diff = 0
                if diff == 0:
                    continue
                items.append({
                    'revision_id': rev['id'],
                    'number': rev['number'],
                    'date': rev['date'],
                    'warehouse': rev['warehouse'],
                    'group': rev['group_name'],
                    'name': r.get('name', ''),
                    'sku': r.get('sku', ''),
                    'price': r.get('price', ''),
                    'book': r.get('book', ''),
                    'fact': r.get('fact', ''),
                    'diff': r.get('diff', ''),
                    'price': r.get('price', ''),
                    'amount': r.get('amount', ''),
                    'row_no': r.get('row_no', ''),
                    'link': f'/rev?revision={rev["id"]}&diff=1',
                })
    return {'items': items, 'total': len(items)}

@router.get('/interesting')
def analytics_interesting():
    """Return interesting events: new revisions and overstock candidates."""
    events = []
    with db() as c:
        revisions = c.execute('SELECT * FROM revisions ORDER BY date DESC,id DESC').fetchall()
        for rev in revisions:
            try:
                raw = validate(json.loads(rev['rows'] or '[]'))
                rows = [dict(r, revision_id=rev['id'], warehouse=rev['warehouse'], group=rev['group_name'], date=rev['date']) for r in raw]
            except Exception:
                rows = []
            if not rows:
                continue
            # Check for overstock candidates (pairs from analyze)
            analysis = analyze(rows)
            for pair in analysis.get('pairs', []):
                from urllib.parse import quote
                short_name = pair.get('short', '')
                extra_name = pair.get('extra', '')
                events.append({
                    'type': 'overstock',
                    'revision_id': rev['id'],
                    'date': rev['date'],
                    'warehouse': rev['warehouse'],
                    'item_name': short_name,
                    'extra_name': extra_name,
                    'overstock_amount': pair.get('quantity', ''),
                    'link': f'/rev?revision={rev["id"]}&diff=1',
                })
            # Compute revision totals
            goods = sum((r['actual']*r['price'] for r in rows), Decimal(0))
            shortage = sum((-r['amount'] for r in rows if r['amount']<0), Decimal(0))
            extra = sum((r['amount'] for r in rows if r['amount']>0), Decimal(0))
            # New revision event (first revision or any new one)
            events.append({
                'type': 'new_revision',
                'revision_id': rev['id'],
                'date': rev['date'],
                'warehouse': rev['warehouse'],
                'number': rev['number'],
                'sum': str(goods),
                'shortage': str(shortage),
                'extra': str(extra),
                'positions': len(rows),
                'discrepancies': sum(r['diff']!=0 for r in rows),
                'summary': f'Новая ревизия: №{rev["number"]} на складе {rev["warehouse"]}',
                'link': f'/monitoring?revision={rev["id"]}',
            })
    # Sort: new revisions first, then overstock events
    events.sort(key=lambda e: (e['type'] == 'overstock', e['date']), reverse=True)
    return {'events': events}

