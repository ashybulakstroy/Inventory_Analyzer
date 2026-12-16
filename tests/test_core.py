import pytest
from app.core import validate,summary,analyze

def row(**kw): return dict(name='Кабель',sku='1',actual='2,5',book='4',diff='-1,5',price='100',**kw)
def test_summary(): assert summary(validate([row()]))['shortage']=='150.0'
def test_bad():
    r=row();r['diff']='2'
    with pytest.raises(ValueError):validate([r])
def test_pairs():
    a=validate([row()])[0];b=dict(a,sku='2',name='Другой',diff=-a['diff'])
    assert len(analyze([dict(x,warehouse='A',group='G',revision_id=1) for x in [a,b]])['pairs'])==1
