import numpy as np
import pytest

from app.training import manager
from app.training.archive import accepted, unique_files
from app.training.digits import build, predict, prepare
import torch


def test_numeric_labels():
    assert accepted('price','3000,00','3000')
    assert not accepted('price','300,00','3000')
    assert accepted('barcode','4006381333931','4006381333931')
    assert not accepted('barcode','4006381333932','4006381333932')
    assert not accepted('sku','012','12')


def test_duplicate_images(tmp_path):
    paths = [tmp_path/'a.png', tmp_path/'b.png']
    for p in paths:
        p.write_bytes(b'same')
    assert len(unique_files(paths))==1


def test_digit_input():
    x = prepare(np.full((12,52),255,np.uint8))
    assert x.shape==(16,112) and not x.any()
    assert len(predict(build(),torch.from_numpy(x)[None,None]))==1


def test_training_guards(monkeypatch):
    with pytest.raises(ValueError):
        manager.start('missing','train')
    with pytest.raises(ValueError):
        manager.start('digits','train',epochs=0)
    monkeypatch.setitem(manager._job,'running',True)
    with pytest.raises(RuntimeError):
        manager.start('digits','train')


def test_recent_runs_filter_before_limit(tmp_path,monkeypatch):
    import json
    path=tmp_path/'history.jsonl'
    runs=[dict(network='symbols',action='train')]
    runs.extend(dict(network='digits',action='collect',samples=i) for i in range(15))
    path.write_text(''.join(json.dumps(r)+'\n' for r in runs),encoding='utf8')
    monkeypatch.setattr(manager,'HISTORY',path)
    monkeypatch.setattr(manager,'_job',{'running':True})
    assert manager.status('symbols')['history']==runs[:1]
    assert manager.status('digits')['history']==runs[:-13:-1]
    assert manager.status('letters')['history']==[]


def test_classifier_requires_independent_examples(monkeypatch,tmp_path):
    monkeypatch.setattr(manager,'ROOT',tmp_path)
    monkeypatch.setattr(manager,'groups',lambda k:{'a':[1,2]})
    assert not manager.describe('documents')['ready']
    monkeypatch.setattr(manager,'groups',lambda k:{'a':[1,2],'b':[3,4]})
    assert manager.describe('symbols')['ready']


def test_photo_split_keeps_source_together(monkeypatch,tmp_path):
    monkeypatch.setattr(manager,'ROOT',tmp_path)
    root=tmp_path/'data/training/symbols'
    root.mkdir(parents=True)
    source=root/'sources.csv'
    rows='class,sample,split,sha256\nleft,a.png,train,a\nleft,b.png,validation,b\nleft,c.png,test,c\n'
    source.write_text(rows,encoding='utf8')
    data={'left':[root/'left'/name for name in ('a.png','b.png','c.png')]}
    assert list(manager.photo_splits(data).values())==['train','validation','test']
    source.write_text(rows.replace('test,c','test,a'),encoding='utf8')
    with pytest.raises(ValueError):
        manager.photo_splits(data)



def test_results_recorded(monkeypatch, tmp_path):
    monkeypatch.setattr(manager,'HISTORY',tmp_path/'history.jsonl')
    monkeypatch.setattr(manager,'_job',{'running':False})
    monkeypatch.setattr(manager,'describe',lambda k:dict(ready=True))
    monkeypatch.setattr(manager,'classify',lambda *args:dict(total=3,correct=2,accuracy=2/3))
    job=manager.start('symbols','train',epochs=2,background=False)
    assert job['steps']==2 and job['total']==3 and not job.get('error')


def test_invalid_parent_model():
    with pytest.raises(ValueError):
        manager.start('digits','train',base='../outside.pt')
    with pytest.raises(ValueError):
        manager.start('letters','train',base='digits_full.pt')


def test_cnn_model_and_grid():
    from app.ocr.digit_check import read_digits
    image = np.full((500,520,3),255,np.uint8)
    assert read_digits(image,[(0,520)])==[]
    image[10:100:20,12:500]=0
    image[10:91,[12,50,150,210,270,330,390,440,499]]=0
    cells = read_digits(image,[(0,520)])
    assert len(cells)==18
    assert [c['field'] for c in cells[:6]]==['sku','barcode','actual','book','diff','price']
