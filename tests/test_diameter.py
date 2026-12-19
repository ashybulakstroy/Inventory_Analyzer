import numpy as np
import pytest
from fastapi import HTTPException

from app.ocr import diameter as ocr
from app.training import diameter as cnn
from app.training.routes import diameter_bulk, diameter_label


def test_training_progress(monkeypatch):
    monkeypatch.setattr(cnn, '_status', {'state':'idle'})
    def run():
        cnn._progress(52, 'Обучение', 'Пакет 2')
        state = cnn.training_status()
        assert state['state']=='running' and state['percent']==52
        assert state['seconds']>=0 and state['detail']=='Пакет 2'
        return {'found':99}
    monkeypatch.setattr(cnn, '_train', run)
    cnn.train()
    assert cnn.training_status()['percent']==100
    assert cnn.training_status()['result']=={'found':99}

    def fail():
        raise RuntimeError('Ошибка проверки')
    monkeypatch.setattr(cnn, '_train', fail)
    with pytest.raises(RuntimeError):
        cnn.train()
    state = cnn.training_status()
    assert state['state']=='error' and 'result' not in state
    assert state['detail']=='Ошибка проверки'


def test_bulk_only_pending_in_case(line):
    for i in range(34):
        cnn.record('other' if i==0 else 'abc','x.png',str(i),'',-1 if i==1 else .98,line,line)
    page = cnn.samples('abc', unmarked=True)
    assert len(page['pending']) == 32 and page['more']
    assert len(cnn.samples('abc',30,True)['items'])==2
    diameter_label(3,'0')
    assert diameter_bulk([1,2,3,4,4],'Ø','abc')=={'updated':1}
    assert diameter_bulk(page['pending'],'Ø','abc')=={'updated':30}
    assert not cnn.samples('abc',unmarked=True)['items']
    with cnn.database() as c:
        assert [r[0] for r in c.execute('SELECT label FROM samples ORDER BY id LIMIT 4')]==[None,None,'0','Ø']
    with pytest.raises(HTTPException):
        diameter_bulk([1],'')


@pytest.fixture
def line(monkeypatch, tmp_path):
    monkeypatch.setattr(cnn, 'ROOT', tmp_path)
    image = np.full((16, 80), 255, dtype=np.uint8)
    image[2:14, 54:64] = 0
    image[2:14, 66:79] = 0
    return image


@pytest.mark.parametrize('score, expected', [(.96, '220'), (.99, 'Ø20')])
def test_size_requires_pixel_confirmation(line, monkeypatch, score, expected):
    monkeypatch.setattr(ocr, 'probability', lambda glyph: score)
    cell = dict(text='Отвод 220', bbox=[0,0,80,16])
    assert ocr.diameter(cell,line,'abc','part.png') == 'Отвод '+expected
    assert not cnn.samples('other')['items']
    item, = cnn.samples('abc')['items']
    assert item['raw']=='Отвод 220' and item['glyph'] and item['line']
    diameter_label(item['id'], 'Ø')
    assert cnn.samples()['reviewed']==1
    with pytest.raises(HTTPException):
        diameter_label(item['id'], 'unknown')
    diameter_label(item['id'], '')
    assert not cnn.samples()['reviewed']


def test_no_model_preserves_number(line, monkeypatch, tmp_path):
    monkeypatch.setattr(cnn, 'MODEL', tmp_path/'absent.pt')
    assert ocr.diameter(dict(text='Отвод 220',bbox=[0,0,80,16]),line)=='Отвод 220'


def test_product_column_does_not_require_keyword(line, monkeypatch):
    monkeypatch.setattr(ocr, 'probability', lambda glyph: .99)
    cell = dict(text='Футорка 032', bbox=[0,0,80,16])
    assert ocr.diameter(cell,line)=='Футорка 032'
    assert ocr.diameter(cell,line,product_name=True)=='Футорка Ø32'
    assert cell['diameter_confirmed']


def test_wrapped_omission_preserves_both_digits(line,monkeypatch):
    cell=dict(text='Шланг 15',bbox=[0,0,80,16],wrapped=True)
    monkeypatch.setattr(ocr,'extract',lambda *args:line)
    monkeypatch.setattr(ocr,'probability',lambda _: .98)
    assert ocr.diameter(cell,line,product_name=True)=='Шланг 15'
    monkeypatch.setattr(ocr,'probability',lambda _: .9999)
    assert ocr.diameter(cell,line,product_name=True)=='Шланг Ø15'
    assert ocr.diameter(dict(cell,wrapped=False),line,product_name=True)=='Шланг 15'


def test_two_marks_and_header(line,monkeypatch):
    monkeypatch.setattr(ocr,'extract',lambda *args:line)
    monkeypatch.setattr(ocr,'probability',lambda _: 1.)
    cell=dict(text='Ёрж 020/ 015',bbox=[0,0,80,16])
    assert ocr.diameter(cell,line,product_name=True)=='Ёрж Ø20/ Ø15'
    assert len(cell['mark_positions'])==2
    title='Ведомость инвентаризации №737 от 13.12.2026'
    assert ocr.diameter(dict(text=title,bbox=[0,0,80,16]),line)==title


def test_unlocated_symbol_is_not_training_data(line):
    cell = dict(text='Муфта 32',bbox=[0,0,80,16])
    assert ocr.diameter(cell,line,'missing')=='Муфта 32'
    item, = cnn.samples('missing')['items']
    assert item['score']<0
    with pytest.raises(HTTPException):
        diameter_label(item['id'], 'Ø')
