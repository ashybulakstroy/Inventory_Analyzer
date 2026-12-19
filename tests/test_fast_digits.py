from types import SimpleNamespace

import numpy as np
from app.ocr.digit_check import primary_cells


def run(values, extra_box=False):
    cells, boxes = [], []
    for i,(key,text) in enumerate(values.items()):
        x=i*40
        cells.append(dict(page=0,field=key,value=text,box=[x,0,x+40,16]))
        boxes.append([[x+1,1],[x+38,1],[x+38,15],[x+1,15]])
    if extra_box:
        boxes.append(boxes[0])
    engine=SimpleNamespace(recognize_txt=lambda batch:SimpleNamespace(txts=['200,00'],scores=[.98]))
    return primary_cells(cells,boxes,np.zeros((16,240,3),np.uint8),engine)


def test_price_needs_confirmation():
    assert not run({'price':'20,00'})
    assert run({'price':'200,00'})=={0:'200,00'}
    assert not run({'price':'200,00'},extra_box=True)


def test_quantities_must_agree():
    assert not run({'actual':'3','book':'5,00','diff':'2,00'})
    assert len(run({'actual':'3','book':'5,00','diff':'-2,00'}))==3
    assert not run({'actual':'3','book':'5,00'})


def test_identifier_routing():
    assert run({'sku':'12345','barcode':'4006381333931'})=={1:'4006381333931'}
    assert not run({'barcode':'4006381333932'})


def test_missing_model_falls_back_once(monkeypatch):
    from app.ocr import digit_check, service
    from unittest.mock import Mock
    read = Mock(side_effect=FileNotFoundError('weights'))
    monkeypatch.setattr(digit_check, 'read_digits', read)
    primary, result = service._automatic_digits(None, [], [], None)
    assert not primary and result['error'] and not result['cells']
    read.assert_called_once()


def test_no_grid_uses_rapidocr(monkeypatch):
    from app.ocr import digit_check, service
    monkeypatch.setattr(digit_check, 'read_digits', lambda *_: [])
    primary, result = service._automatic_digits(None, [], [], None)
    assert not primary and result['accepted'] == 0 and not result.get('error')


def test_failed_selection_discards_partial_predictions(monkeypatch):
    from app.ocr import digit_check, service
    from unittest.mock import Mock
    monkeypatch.setattr(digit_check, 'read_digits', lambda *_: [{'primary':True}])
    monkeypatch.setattr(digit_check, 'primary_cells', Mock(side_effect=RuntimeError()))
    primary, result = service._automatic_digits(None, [], [], None)
    assert not primary and not result['cells'] and result['error']
