from app.ocr.retry import consensus


def test_two_models_required():
    a, b = ('32/15', .98), ('32/5', .97)
    assert consensus([[a,a,a],[b,b,b]], True) is None
    assert consensus([[a,a,a],[a,b,b]], True) == a[0]
    assert consensus([[a,a,a],[(a[0],.6),b,b]], True) is None
    assert consensus([[a,a,a]], True) is None


def test_preserve_leading_zeros():
    group = [('00123',.96)] * 3
    assert consensus([group,group],False) == '00123'


def test_confirmed_mark_does_not_override_size_disagreement():
    a = [('Футорка 232', .98)]*3
    b = [('Футорка 032', .98)]*3
    assert consensus([a,b],True) is None
    assert consensus([a,b],True,'Футорка Ø32') == 'Футорка Ø32'
    assert consensus([a,[('Футорка 002', .98)]*3],True,'Футорка Ø32') is None
