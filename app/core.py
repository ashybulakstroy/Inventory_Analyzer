from decimal import Decimal
from collections import Counter

def number(v):
    d=Decimal(str(v).replace(' ','').replace('\u00a0','').replace(',','.'))
    if not d.is_finite(): raise ValueError('Некорректное число')
    return d

def validate(rows):
    result=[]
    for r in rows:
        x=dict(r)
        x['sku']=str(r.get('sku') or '').strip()
        for k in ('actual','book','price','diff'): x[k]=number(r[k])
        if min(x['price'],x['actual'])<0 or x['actual']-x['book']!=x['diff']: raise ValueError('Ошибка количества: '+str(r.get('name')))
        if not str(r.get('name','')).strip(): raise ValueError('Пустое название')
        x['name_upper']=str(r.get('name','')).upper()
        x['amount']=x['diff']*x['price']; result.append(x)
    return result

def summary(rows):
    return {'shortage':str(sum((-r['amount'] for r in rows if r['amount']<0),Decimal(0))), 'extra':str(sum((r['amount'] for r in rows if r['amount']>0),Decimal(0))), 'positions':len(rows),'discrepancies':sum(r['diff']!=0 for r in rows)}

def analyze(rows):
    counts=Counter((r['warehouse'],r['sku']) for r in rows if r['diff'] and r['sku'])
    pairs=[]
    for a in rows:
        if a['diff']>=0: continue
        for b in rows:
            if b['diff']<=0 or a['revision_id']!=b['revision_id'] or a['sku']==b['sku']: continue
            if a['group'] and a['group']==b['group'] and -a['diff']==b['diff']:
                pairs.append({'short':a['name'],'extra':b['name'],'revision_id':a['revision_id'],'quantity':str(b['diff']),'status':'candidate','short_row':a.get('row_no',''),'extra_row':b.get('row_no','')})
    return {'repeat':[r for r in rows if r['sku'] and counts[r['warehouse'],r['sku']]>=2 and r['diff']], 'suspect':[r for r in rows if r['diff'] and (not r['sku'] or r['book']<0 or r['price']==0)],'pairs':pairs}
