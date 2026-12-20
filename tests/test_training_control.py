from copy import deepcopy

import numpy as np
import pytest
import torch
from PIL import Image

from app.training import diameter, manager, train_digits
from app.training.control import EarlyStopping, partition, fingerprint


def test_plateau_reduces_rate_then_restores_best_epoch():
    net = torch.nn.Linear(1, 1)
    opt = torch.optim.Adam(net.parameters(), lr=.01)
    control = EarlyStopping(net,opt)
    for i,error in enumerate([1.,.7,.8,.9,.95]):
        with torch.no_grad():
            net.weight.fill_(i)
        stop = control.step(1.,error,.5)
        if i==1:
            best = deepcopy(net.state_dict())
        assert stop == (i==4)
    assert control.history[3]['next_lr']==.005
    assert control.history[4]['lr']==.005
    assert control.stats()['best_epoch']==2
    control.restore()
    assert torch.equal(net.weight,best['weight'])
    assert not net.training


def test_balanced_split_excludes_repeated_images():
    rows=[(np.array([i]),i%2) for i in range(16)]
    splits=partition(rows*4)
    keys=[{fingerprint(x) for x,_ in group} for group in splits]
    assert sum(map(len,keys))==len(set.union(*keys))==16
    assert all({label for _,label in group}=={0,1} for group in splits)
    with pytest.raises(ValueError):
        partition(rows+[(rows[0][0],1)])


def test_diameter_gate():
    old=dict(found=95,false_positive=0,real=dict(found=7,false_positive=0))
    assert not diameter.rejection(old,old)
    assert diameter.rejection(dict(old,found=94),old)
    assert diameter.rejection(dict(old,real=dict(found=6,false_positive=0)),old)
    assert diameter.rejection(dict(old,false_positive=1),None)


@pytest.mark.parametrize('key',['symbols','documents','letters'])
def test_classifier_checkpoint(tmp_path,monkeypatch,key):
    monkeypatch.setattr(manager,'ROOT',tmp_path)
    torch.set_num_threads(2)
    for cls in range(2):
        root=tmp_path/'data/training'/key/str(cls)
        root.mkdir(parents=True)
        for i in range(4):
            Image.new('L',(64,64),cls*200+i).save(root/f'{i}.png')
    first=manager.classify(key,3,'first',lambda *a,**kw: None)
    assert len(first['curve'])==3 and first['improved']
    best=root.parent/'models/best.pt'
    initial=best.read_bytes()
    second=manager.classify(key,3,'second',lambda *a,**kw: None)
    assert second['previous']==first['correct'] and not second['improved']
    assert initial==best.read_bytes()


def test_digit_comparison_and_split(tmp_path,monkeypatch):
    monkeypatch.setattr(train_digits,'MODELS',tmp_path/'models')
    monkeypatch.setattr(train_digits,'RESULTS',tmp_path/'results')
    rng=np.random.default_rng(2)
    data=[(dict(file=str(i//5),row=i,field='sku',label=str(i%10),tiny='',
                split='train' if i<10 else 'test'),rng.random((16,112),dtype=np.float32))
          for i in range(15)]
    data.append((dict(data[-1][0]),data[0][1]))
    train,val,test=train_digits.split_cells(*zip(*data))
    assert len(train)==len(val)==len(test)==5
    result=train_digits.fit(data,epochs=2,tag='trial')
    assert result['completed']==2 and result['total']==5
    assert not (tmp_path/'models/digits_full.pt').exists()
    next_run=train_digits.fit(data,epochs=1,tag='next',base='digits_trial.pt')
    assert next_run['previous']==result['correct']


def test_digit_promotion_guards(tmp_path):
    from app.training.archive import FIELDS
    from app.training.digits import build,load
    check=train_digits.promotion_block
    test=[dict(file=str(i//80),field=FIELDS[i%6]) for i in range(210)]
    assert check(test,210,None,None,.98)==''
    assert check(test[:150],150,None,None,1)
    assert check(test,209,None,None,1)
    assert check(test,210,None,None,.97)
    assert check(test,210,'old.pt',None,1)
    assert check(test,210,None,210,1)
    assert check([dict(r,file='one') for r in test],210,None,None,1)
    assert check([dict(r,field='sku') for r in test],210,None,None,1)
    path=tmp_path/'active.pt'
    model=build()
    train_digits.publish(model,path)
    assert all(a.equal(b) for a,b in zip(load(path).parameters(),model.parameters()))


def test_digit_scale_independent_of_column():
    from app.training.digits import prepare
    crop=np.full((14,40),255,np.uint8)
    crop[3:11,2:6]=0
    assert np.allclose(prepare(crop),prepare(np.repeat(np.repeat(crop,2,0),2,1)))
    assert np.array_equal(prepare(crop),prepare(np.pad(crop,((0,0),(0,12)),constant_values=255)))

