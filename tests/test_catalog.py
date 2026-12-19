import sqlite3

import pytest

from app.catalog import Catalog
from app.database.db import ensure_schema, upsert_product
from app.core import validate, analyze

ITEM = dict(name='Pipe 32', sku='X', barcode='4006381333931', price='10')


@pytest.fixture
def conn():
    c = sqlite3.connect(':memory:')
    c.row_factory = sqlite3.Row
    ensure_schema(c)
    upsert_product(c, ITEM)
    yield c
    c.close()


@pytest.mark.parametrize('field,value', [
    ('name', 'Pipe 3Z'), ('sku', 'Y'), ('barcode', '4006381333932'), ('sku', '')
])
def test_two_fields_correct_third(conn, field, value):
    row = {**ITEM, field: value, 'price': '55'}
    assert Catalog(conn).match(row) == ('corrected', 1, {field: ITEM[field]})
    assert row[field] == value and row['price'] == '55'


def test_normalized_match(conn):
    assert Catalog(conn).match(dict(ITEM, name=' pipe   32 ', sku='x')) == ('matched', 1, {})


@pytest.mark.parametrize('changes', [
    dict(barcode='5901234123457'), dict(sku='Y', barcode='222'), dict(name='Other', sku='Z')
])
def test_review_preserves_catalog(conn, changes):
    row = dict(ITEM, **changes, price='99')
    assert Catalog(conn).match(row) == ('review', None, {})
    upsert_product(conn, row)
    assert conn.execute('SELECT price FROM products WHERE id=1').fetchone()[0] == '10'


def test_conflicting_fields(conn):
    upsert_product(conn, dict(name='Other',sku='Y',barcode='222'))
    assert Catalog(conn).match(dict(ITEM,sku='Y'))[0] == 'review'


def test_duplicate_candidates(conn):
    conn.execute('INSERT INTO products(name,name_upper,sku,barcode) SELECT name,name_upper,sku,barcode FROM products')
    assert Catalog(conn).match(ITEM)[0] == 'review'


def test_no_sku():
    row = validate([dict(name='Pipe', actual=1,book=2,diff=-1,price=10)])[0]
    assert analyze([dict(row,warehouse='A',revision_id=1,group='G')])['suspect']
