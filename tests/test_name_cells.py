import numpy as np

from app.ocr.name_cells import name_cells, normalize_terms, unwrap


def test_wrapped_name_trims_blank_tail_without_copying_middle_row():
    image = np.full((21,200,3),255,np.uint8)
    image[2:9,2:182:3] = 0
    image[12:20,2:16:3] = 0
    joined = unwrap(image)
    assert joined.shape[1]<210
    assert np.count_nonzero(joined==0)==np.count_nonzero(image==0)


def test_ruled_rows():
    image = np.full((100, 180, 3), 255, dtype=np.uint8)
    header = [[45, 1], [65, 1], [65, 15], [45, 15]]
    assert not list(name_cells(image, header))
    image[20:81, [10,110]] = 0
    image[20:81:15,10:111] = 0
    for y in (24,39,54,69):
        image[y:y+5,14:70:5] = 0
    cells = list(name_cells(image, header))
    assert len(cells) == 4
    assert cells[-1][:2] == (65,80)
    assert cells[-1][2].shape == (28,120,3)


def test_fix_only_known_words():
    assert normalize_terms('Адаnтер 25/15 nana') == 'Адаптер 25/15 папа'
    assert normalize_terms('Banana SDR 9 ATM 20') == 'Banana SDR 9 ATM 20'
    assert normalize_terms('Дрель ЕРА (EED-10PР 13008т)') == 'Дрель EPA (EED-10PP 1300Вт)'
    assert normalize_terms('Груз 13008т') == 'Груз 13008т'


def test_mostly_wrapped_rows(monkeypatch):
    from types import SimpleNamespace
    from app.ocr import name_cells as module

    image = np.full((130,180,3),255,np.uint8)
    header = [[45,1],[65,1],[65,15],[45,15]]
    image[20:102,[10,110]] = 0
    image[[20,42,64,86,101],10:111] = 0
    for y in (23,34,45,56,67,78,90):
        image[y:y+5,14:70:5] = 0

    def recognize(inputs):
        if len(inputs)==4:
            return SimpleNamespace(txts=['A','B','C','D'], scores=[.9]*4)
        assert len(inputs)==6
        return SimpleNamespace(txts=['Дрель','900Вт','Пила','','Насос','350Вт'],
                               scores=[.95,.95,.95,.95,.95,.4])

    monkeypatch.setattr(module,'name_engine',lambda: SimpleNamespace(recognize_txt=recognize))
    monkeypatch.setattr(module,'diameter',lambda *args,**kwargs: None)
    rows = module.read_names(image,{0:header})
    assert [row['text'] for row in rows]==['Дрель 900Вт','B','C','D']
    assert [row['line_reading'] for row in rows]==[True,False,False,False]
