import numpy as np

from app.ocr.name_cells import name_cells, normalize_terms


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
