import importlib
import base64
from contextlib import closing

import pytest
from fastapi import HTTPException
from PIL import Image

from app.documents.assembly import assemble, kind, span
from app.web import parts, routes

db_module = importlib.import_module('app.database.db')


def doc(role, first, last, **extras):
    rows = [dict(row_no=i,name='Valve',actual='1',book='2',diff='-1',price='2.50')
            for i in range(first,last+1)]
    info = dict(structure=dict(header=role in ('head','single'),totals=role in ('tail','single')),
                rows=rows,pixel=role,source='ignored.jpg')
    if info['structure']['header']:
        info.update(number='709',date='2026-12-02',warehouse='East',group='Fittings')
    if info['structure']['totals']:
        info.update(shortage=str(last*2.5),extra='0')
    return dict(info,**extras)


@pytest.mark.parametrize('role',['head','single','tail','partial'])
def test_structural_roles(role):
    assert kind(doc(role,1,2,source='head_tail_single.png'))==role


@pytest.mark.parametrize('start,stop',[(3,4),(5,6),(6,9)])
def test_gap_or_overlap(start,stop):
    a,b=doc('head',1,3),doc('tail',start,stop)
    assert not assemble(a,[a,b])[0]


@pytest.mark.parametrize('override',[{'date':'2026-12-04'},{'warehouse':'West'},{'number':'88'},
                                     {'group':'Other'},{'extra':'0.01'},{'shortage':'1'}])
def test_conflict(override):
    a,b=doc('head',1,2),doc('tail',3,5,**override)
    assert not assemble(b,[a,b])[0]


def test_internal_duplicate_and_ambiguous_match():
    a,b=doc('head',1,2),doc('tail',3,5)
    assert not assemble(a,[a,b,dict(b,pixel='another')])[0]
    b['rows'][1]['row_no']=3
    assert not span(b) and not assemble(a,[a,b])[0]


@pytest.fixture
def folders(tmp_path,monkeypatch):
    dirs = {key:tmp_path/'data'/key for key in ('input','partial','archive','output')}
    for path in dirs.values():
        path.mkdir(parents=True)
    monkeypatch.setattr(parts,'ROOT',tmp_path)
    monkeypatch.setattr(parts,'FOLDERS',dirs)
    monkeypatch.setattr(routes,'ROOT',tmp_path)
    monkeypatch.setattr(routes,'INPUT',dirs['input'])
    monkeypatch.setattr(routes,'ARCHIVE',dirs['archive'])
    monkeypatch.setattr(db_module,'OUT',dirs['output'])
    return dirs


def image(folder,name,color):
    path = folder/name
    Image.new('RGB',(48,32),color).save(path)
    return path


def test_reverse_order_and_duplicate(folders):
    path=image(folders['input'],'end.jpeg','white')
    b=doc('tail',3,5,source=path.name)
    saved=routes.import_revision(b)
    assert saved['partial'] and not path.exists()
    pending=folders['partial']/saved['source']
    assert pending.exists() and parts.reopen(pending.name)['rows']==b['rows']
    duplicate=image(folders['input'],'copy.png','white')
    assert parts.identity(duplicate)[0]!=parts.identity(pending)[0]
    assert parts.identity(duplicate)[1]==parts.identity(pending)[1]
    assert routes.import_revision(dict(b,source=duplicate.name))['duplicate']
    assert len(parts.waiting())==1
    with closing(db_module.db()) as c:
        assert c.execute('select count(*) from revisions').fetchone()[0]==0
    head=image(folders['input'],'begin.png','black')
    result=routes.import_revision(doc('head',1,2,source=head.name))
    assert result['sources']==['begin.png','end.jpeg']
    assert not pending.exists() and not pending.with_suffix('.json').exists()
    assert result['summary']['shortage']=='12.50'
    with pytest.raises(HTTPException) as exc:
        routes.import_revision(dict(b,source=duplicate.name))
    assert exc.value.status_code==409
    assert len(list((parts.ROOT/'data/training/documents/inventory').glob('*')))==2


def test_three_way_indexed_input_archive(folders):
    image(folders['input'],'middle.png','red')
    image(folders['input'],'start.png','blue')
    image(folders['archive'],'tail.png','green')
    candidates=parts.candidates('middle.png')
    assert {v['folder'] for v in candidates}=={'input','archive'}
    for item in candidates:
        fragment=doc('head',1,2) if item['folder']=='input' else doc('tail',5,7)
        parts.index(dict(fragment,**item))
    assert not parts.candidates('middle.png')
    result=routes.import_revision(doc('partial',3,4,source='middle.png'))
    assert [r['row_no'] for r in result['rows']]==list(range(1,8))
    with closing(db_module.db()) as c:
        assert c.execute('select count(*) from revisions').fetchone()[0]==1
        assert [tuple(r) for r in c.execute('select row_start,row_end from revision_files order by row_start')]==[(1,2),(3,4),(5,7)]


def test_wrong_totals_keep_both_pending(folders):
    image(folders['input'],'head.png','yellow')
    image(folders['input'],'tail.png','black')
    assert routes.import_revision(doc('tail',2,3,source='tail.png',shortage='5'))['partial']
    assert routes.import_revision(doc('head',1,1,source='head.png'))['partial']
    assert len(parts.waiting())==2
    with closing(db_module.db()) as c:
        assert c.execute('SELECT COUNT(*) FROM revisions').fetchone()[0]==0


def test_single_unchanged(folders):
    image(folders['input'],'single.png','blue')
    result=routes.import_revision(doc('single',1,3,source='single.png'))
    assert result['summary']['positions']==3 and result['id']==1
    assert (folders['archive']/'single.png').exists()


def test_clipboard_duplicate_reuses_pending_file(folders):
    original=image(folders['input'],'from-file.jpg','white')
    saved=routes.import_revision(doc('head',1,2,source=original.name))
    from io import BytesIO
    clipboard=BytesIO()
    Image.new('RGB',(48,32),'white').save(clipboard,format='PNG')
    response=routes.upload_image({'data':base64.b64encode(clipboard.getvalue()).decode()})
    assert response['duplicate'] and response['source']==saved['source']
    assert response['folder']=='partial' and not list(folders['input'].iterdir())


def test_same_pixels_only_listed_once(folders):
    image(folders['input'],'first.jpg','white')
    image(folders['input'],'second.png','white')
    image(folders['input'],'third.png','black')
    assert routes.images()==['first.jpg','third.png']
