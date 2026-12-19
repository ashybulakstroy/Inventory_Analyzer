"""Validate and assemble one to three ordered inventory fragments."""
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

    def visit(chain, next_number):
        nonlocal rejected
        for doc, following in starts.get(next_number, []):
            if len(matches)>1:
                return
            role = kind(doc)
            if not chain and role!='head' or chain and role=='head':
                continue
            parts = chain+[doc]
            if role=='tail':
                if not any(d['pixel']==current['pixel'] for d in parts):
                    continue
                merged = combine(parts)
                if merged:
                    matches.append((parts,merged))
                else:
                    rejected = True
            elif len(parts)<3:
                visit(parts, following)

    visit([],1)
    if len(matches)==1:
        return matches[0], ''
    if matches:
        return None, 'Подходит несколько комплектов. Нужна проверка реквизитов.'
    if rejected:
        return None, 'Проверьте реквизиты, строки и итоги всех частей.'
    needed = {'head':'продолжение с итогами','tail':'начало ведомости','partial':'начало и конец ведомости'}
    return None, 'Нужно '+needed[kind(current)]+'.'
