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
