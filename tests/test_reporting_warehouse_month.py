import json
import pytest
from app.reporting.routes import build_warehouse_month_report


def row(actual, book, diff, price, name='Товар'):
    return {'name': name, 'actual': actual, 'book': book, 'diff': diff, 'price': price}


def rev(warehouse, day, rows, number='1'):
    return {'warehouse': warehouse, 'date': day, 'number': number,
            'rows': json.dumps(rows, ensure_ascii=False)}


def test_monthly_totals_by_warehouse_and_period():
    revisions = [
        # Склад А, ноябрь: +100
        rev('Склад А', '2026-11-10', [row('5', '4', '1', '100')], '1'),
        # Склад А, ноябрь: недостача 100 и излишек 50 -> итог -50
        rev('Склад А', '2026-11-25', [
            row('3', '5', '-2', '50'),
            row('7', '5', '2', '25'),
        ], '2'),
        # Склад А, декабрь: +40
        rev('Склад А', '2026-12-01', [row('6', '2', '4', '10')], '3'),
        # Вне периода
        rev('Склад А', '2027-01-05', [row('9', '1', '8', '10')], '4'),
        # Другой склад
        rev('Склад Б', '2026-11-15', [row('1', '11', '-10', '1000')], '5'),
    ]
    report = build_warehouse_month_report(revisions, 'Склад А', '2026-11-01', '2026-12-31')
    assert report['warehouse'] == 'Склад А'
    assert report['date_from'] == '2026-11-01' and report['date_to'] == '2026-12-31'
    assert [m['month'] for m in report['months']] == ['2026-11', '2026-12']
    assert [m['label'] for m in report['months']] == ['Ноябрь 2026', 'Декабрь 2026']

    nov = report['months'][0]
    assert nov['revisions'] == 2 and nov['positions'] == 3 and nov['discrepancies'] == 3
    assert nov['shortage_positions'] == 1 and nov['extra_positions'] == 2
    assert nov['qty'] == '15'
    assert nov['goods_sum'] == '825'
    assert nov['shortage'] == '100' and nov['extra'] == '150'
    assert nov['result'] == '50' and nov['status'] == 'positive'

    dec = report['months'][1]
    assert dec['revisions'] == 1 and dec['positions'] == 1
    assert dec['goods_sum'] == '60' and dec['extra'] == '40' and dec['result'] == '40'

    totals = report['totals']
    assert totals['revisions'] == 3 and totals['positions'] == 4 and totals['discrepancies'] == 4
    assert totals['goods_sum'] == '885'
    assert totals['shortage'] == '100' and totals['extra'] == '190'
    assert totals['result'] == '90' and totals['status'] == 'positive'


def test_monthly_negative_and_zero_statuses():
    revisions = [
        rev('Склад', '2026-10-02', [row('1', '3', '-2', '50')], '1'),  # -100
        rev('Склад', '2026-11-02', [row('5', '5', '0', '50')], '2'),   # 0
        rev('Склад', '2026-12-02', [row('5', '3', '2', '50')], '3'),   # +100
    ]
    report = build_warehouse_month_report(revisions, 'Склад', '2026-10-01', '2026-12-31')
    assert [(m['month'], m['result'], m['status']) for m in report['months']] == [
        ('2026-10', '-100', 'negative'),
        ('2026-11', '0', 'zero'),
        ('2026-12', '100', 'positive'),
    ]
    assert report['totals']['result'] == '0' and report['totals']['status'] == 'zero'


def test_empty_result_and_period_validation():
    report = build_warehouse_month_report([], 'Склад', '2026-01-01', '2026-12-31')
    assert report['months'] == []
    assert report['totals']['revisions'] == 0 and report['totals']['result'] == '0'

    with pytest.raises(ValueError):
        build_warehouse_month_report([], '', '2026-01-01', '2026-12-31')
    with pytest.raises(ValueError):
        build_warehouse_month_report([], 'Склад', '2026-12-31', '2026-01-01')
    with pytest.raises(ValueError):
        build_warehouse_month_report([], 'Склад', 'not-a-date', '2026-01-01')
