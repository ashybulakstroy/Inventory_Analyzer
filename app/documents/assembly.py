"""Validate and assemble any number of ordered inventory fragments."""
from datetime import date
from app.core import number, summary, validate

KEYS = ('number', 'date', 'warehouse', 'group')
TOTALS = ('shortage', 'extra')


def clean(value):
    return ' '.join(str(value if value is not None else '').split())


def kind(doc):
    flags = doc.get('structure', {})
    header = flags.get('header', bool(clean(doc.get('number'))))
    totals = flags.get('totals', all(clean(doc.get(k)) for k in TOTALS))
    if header and totals:
        return 'single'
    if header:
        return 'head'
    return 'tail' if totals else 'partial'


def span(doc):
    numbers = [clean(row.get('row_no')) for row in doc.get('rows', [])]
    if not numbers or not all(s.isdecimal() and len(s)<=9 for s in numbers):
        return None
    start = int(numbers[0])
    if start<1 or any(int(s)!=start+i for i,s in enumerate(numbers)):
        return None
    return start, start+len(numbers)-1


def combine(chain):
    result = {}
    for key in KEYS:
        values = [clean(d.get(key)) for d in chain if clean(d.get(key))]
        if not values or len({v.casefold() for v in values})!=1:
            return None
        result[key] = values[0]
    try:
        result['date'] = date.fromisoformat(result['date']).isoformat()
        rows = validate([r for d in chain for r in d['rows']])
        sums = summary(rows)
        for key in TOTALS:
            if number(chain[-1][key]) != number(sums[key]):
                return None
        return dict(result, rows=rows, summary=sums)
    except (ValueError, TypeError, KeyError, ArithmeticError):
        return None


def assemble(current, documents):
    """Return only an unambiguous chain containing the selected image."""
    if not span(current):
        return None, 'Проверьте номера строк — есть пропуски или повторы.'
    starts = {}
    for doc in documents:
        bounds = span(doc)
        if bounds and kind(doc) != 'single':
            starts.setdefault(bounds[0], []).append((doc,bounds[1]+1))
    matches = []
    rejected = False

    stack = [([], 1)]
    first, last = span(current)
    while stack and len(matches)<2:
        chain, next_number = stack.pop()
        for doc, following in starts.get(next_number, ()):
            role = kind(doc)
            if (not chain) != (role == 'head'):
                continue
            # A continuous chain must include the selected interval exactly once.
            if next_number <= last and following > first and doc['pixel'] != current['pixel']:
                continue
            parts = chain+[doc]
            if role == 'tail':
                if following <= last:
                    continue
                merged = combine(parts)
                if merged:
                    matches.append((parts,merged))
                    if len(matches)>1:
                        break
                else:
                    rejected = True
            else:
                stack.append((parts,following))
    if len(matches)==1:
        return matches[0], ''
    if matches:
        return None, 'Подходит несколько комплектов. Нужна проверка реквизитов.'
    if rejected:
        return None, 'Проверьте реквизиты, строки и итоги всех частей.'
    needed = {'head':'продолжение с итогами','tail':'начало ведомости','partial':'начало и конец ведомости'}
    return None, 'Нужно '+needed[kind(current)]+'.'


def compatible(a, b):
    return all(not clean(a.get(k)) or not clean(b.get(k)) or
               clean(a[k]).casefold()==clean(b[k]).casefold() for k in KEYS)


def fragment_summary(doc):
    try:
        return summary(validate(doc['rows']))
    except (ValueError, KeyError, TypeError, ArithmeticError):
        return None


def progress(current, documents):
    bounds = span(current)
    if not bounds:
        return {'error':'Проверьте нумерацию строк этой части.'}
    group = [d for d in documents if span(d) and compatible(current,d)]
    tails = [d for d in group if kind(d)=='tail' and span(d)[1]>=bounds[1]]
    tail = current if kind(current)=='tail' else tails[0] if len(tails)==1 else None
    total = span(tail)[1] if tail else None
    parts = [current]
    ambiguous = False
    for doc in sorted(group, key=span):
        if doc is current or (total and span(doc)[1]>total):
            continue
        if kind(doc)=='tail' and doc is not tail:
            continue
        if tail and not compatible(doc,tail):
            continue
        if any(not compatible(doc,p) or
               max(span(doc)[0],span(p)[0])<=min(span(doc)[1],span(p)[1]) for p in parts):
            ambiguous = True
            break
        parts.append(doc)
    if ambiguous:
        parts = [current]
        if tail is not current:
            total = tail = None
    ranges = sorted(span(d) for d in parts)
    gaps = []
    start = 1
    for left,right in ranges:
        if left>start:
            gaps.append([start,left-1])
        start = right+1
    info = dict(ranges=ranges, missing=gaps, total=total, ambiguous=ambiguous,
                received=sum(b-a+1 for a,b in ranges))
    amounts = [fragment_summary(d) for d in parts]
    if not all(amounts):
        return dict(info,error='Проверьте арифметику строк.')
    if tail:
        try:
            info['remaining'] = {k:str(number(tail[k])-sum(number(a[k]) for a in amounts))
                                 for k in TOTALS}
        except (ValueError, KeyError, ArithmeticError):
            info['error']='Проверьте общие итоги в последней части.'
    return info
