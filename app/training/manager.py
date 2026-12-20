"""Training jobs. One CPU job at a time in the local application."""
import json
import threading
import uuid
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from .archive import ARCHIVE, INDEX, collect, read_index, unique_files
from .cnn import SimpleCNN, CNNTrainer
from .control import partition, fingerprint
from .dataset import list_images, load_image_array
from .digits import ALPHABET
from .train_digits import ROOT, dataset, fit

NETWORKS = {'digits':'Цифры','documents':'Типы документов','symbols':'Знаки','letters':'Буквы'}
HISTORY = ROOT/'data/training/history.jsonl'
_guard = threading.Lock()
_job = {'running':False}


def groups(network):
    root = ROOT/'data/training'/network
    result = {}
    seen = set()
    for folder in sorted(root.iterdir()) if root.exists() else []:
        if not folder.is_dir() or folder.name.startswith('.'):
            continue
        files = unique_files(list_images(folder))
        if files:
            if seen.intersection(files):
                raise ValueError('Один образец имеет разные метки классов')
            seen.update(files)
            result[folder.name] = [files[k] for k in sorted(files)]
    return result


def photo_splits(data):
    sources = read_index(ROOT/'data/training/symbols/sources.csv')
    if not sources:
        return {}
    labels = {(r['class'],r['sample']):r for r in sources}
    partitions, photos = {}, {}
    for label,files in data.items():
        for path in files:
            row=labels.get((label,path.name))
            if not row:
                raise ValueError('Укажите источник нового фрагмента в symbols/sources.csv')
            split=row['split']
            if split not in ('train','validation','test') or photos.setdefault(row['sha256'],split)!=split:
                raise ValueError('Проверьте распределение фотографий по выборкам')
            partitions[path]=split
        if {partitions[p] for p in files}!={'train','validation','test'}:
            raise ValueError('Для каждого знака нужны фотографии во всех трёх выборках')
    return partitions


def describe(key):
    info = dict(id=key,title=NETWORKS[key])
    if key=='digits':
        records = read_index()
        counts = Counter(''.join(r['label'] for r in records if r['split']=='train'))
        train = sum(r['split']=='train' for r in records)
        files = list_images(ARCHIVE)
        info.update(images=len(files),unique=len(unique_files(files)),
                    used=len({r['file'] for r in records}), fields=dict(Counter(r['field'] for r in records)))
        counts = {k:counts[k] for k in ALPHABET[1:]}
        info.update(train=train,test=len(records)-train,counts=counts,
                    ready=0<train<len(records) and all(counts[str(i)] for i in range(10)))
    else:
        data = groups(key)
        counts = {name:len(files) for name,files in data.items()}
        test = sum(max(1,n//5)*(2 if n>=3 else 1) for n in counts.values())
        if key=='symbols':
            try:
                splits=photo_splits(data)
            except ValueError as exc:
                info.update(counts=counts,train=sum(counts.values()),test=0,ready=False,problem=str(exc))
                return info
            if splits:
                sizes=Counter(splits.values())
                test=sizes['validation']+sizes['test']
                info.update(photo_counts=sizes)
        info.update(counts=counts,train=sum(counts.values())-test,test=test,
                    ready=len(counts)>=2 and min(counts.values())>=2)
    return info


def symbol_image(path):
    """Preserve the aspect ratio of a real glyph, including its one-pixel margin."""
    from PIL import Image,ImageOps
    with Image.open(path) as source:
        gray=ImageOps.autocontrast(source.convert('L'))
        centered=ImageOps.pad(gray,(64,64),color=255)
        return np.asarray(centered,dtype=np.float32)[None]/255.


def classify(network,epochs,tag,report):
    data = groups(network)
    partitions = photo_splits(data) if network=='symbols' else {}
    original_test=[]
    if partitions:
        splits = dict(train=[],validation=[],test=[])
        seen=set()
        for label,files in enumerate(data.values()):
            for path in files:
                image=symbol_image(path)
                key=fingerprint(image)
                if key in seen:
                    raise ValueError('Повтор изображения в выборке знаков')
                seen.add(key)
                splits[partitions[path]].append((image,label))
                if partitions[path]=='test':
                    original_test.append(path)
        train,validation,test=splits.values()
    else:
        train, validation, test = partition(
            (load_image_array(path)[None],label)
            for label,files in enumerate(data.values()) for path in files)
    def arrays(items):
        x,y = zip(*items)
        return np.stack(x), np.array(y)
    x,y = arrays(train)
    vx,vy = arrays(validation)
    separate = len({label for _,label in test})==len(data)
    tx,ty = arrays(test if separate else validation)
    torch.manual_seed(25)
    trainer = CNNTrainer(SimpleCNN(num_classes=len(data)),epochs=epochs,device='cpu')
    trainer.fit(x,y,vx,vy,report=report)
    predictions = trainer.predict(tx)
    correct = int((predictions==ty).sum())
    metrics = {}
    if network=='symbols':
        metrics=dict(photo_split=bool(partitions),training=len(train),validation=len(validation),
                     by_class={name:[int(((predictions==ty)&(ty==i)).sum()),int((ty==i).sum())]
                               for i,name in enumerate(data)})
    model = f'{network}_{tag}.pt'
    models = ROOT/'data/training'/network/'models'
    models.mkdir(parents=True,exist_ok=True)
    best = models/'best.pt'
    previous = None
    prior = [best] if best.exists() else sorted(models.glob(f'{network}_*.pt'),reverse=True)
    for path in prior:
        old = torch.load(path,map_location='cpu',weights_only=True)
        if old['classes']==list(data):
            baseline = SimpleCNN(num_classes=len(data))
            baseline.load_state_dict(old['weights'])
            with torch.no_grad():
                old_input=tx
                if original_test and not old.get('preserve_ratio'):
                    old_input=np.stack([load_image_array(p)[None] for p in original_test])
                previous = int((baseline.eval()(old_input).argmax(1).numpy()==ty).sum())
            if not best.exists():
                torch.save(old,best)
            break
    saved = {'weights':trainer.model.state_dict(),'classes':list(data)}
    if partitions:
        saved['preserve_ratio']=True
    torch.save(saved,models/model)
    improved = previous is None or correct>previous
    if improved:
        torch.save(saved,best)
    return dict(model=model,correct=correct,total=len(ty),accuracy=correct/len(ty),
                previous=previous, improved=improved,separate=separate,**metrics,**trainer.control.stats())


def versions():
    return sorted(p.name for p in (ROOT/'data/training/digits/models').glob('digits_*.pt') if p.is_file())


def run(network,action,epochs,base=None):
    def report(step,steps,stage,**extra):
        with _guard:
            _job.update(step=step,steps=steps,stage=stage,**extra)
    try:
        tag = datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:5]
        if action=='collect':
            collect(report)
        else:
            if not describe(network)['ready']:
                raise ValueError('Недостаточно данных для обучения и независимой проверки')
            if network=='digits':
                result = fit(list(dataset(INDEX)),epochs=epochs,report=report,tag=tag,base=base)
                result.update(model=f'digits_{tag}.pt')
            else:
                result = classify(network,epochs,tag,report)
            done = result.get('completed',epochs)
            report(done,done,'Ранняя остановка' if result.get('stopped') else 'Обучение завершено',**result)
    except Exception as exc:
        report(0,1,'Ошибка',error=str(exc))
    finally:
        with _guard:
            _job.update(running=False,finished=datetime.now().isoformat(timespec='seconds'))
            HISTORY.parent.mkdir(exist_ok=True)
            with HISTORY.open('a',encoding='utf8') as stream:
                stream.write(json.dumps(_job,ensure_ascii=False)+'\n')


def start(network,action,epochs=24,background=True,base=None):
    if network not in NETWORKS or action not in ('train','collect') or (action=='collect' and network!='digits'):
        raise ValueError('Неизвестное действие')
    if base and (network!="digits" or action!="train" or base not in versions()):
        raise ValueError("Недоступная версия CNN")
    if not 1<=epochs<=100:
        raise ValueError('Укажите от 1 до 100 эпох')
    with _guard:
        if _job['running']:
            raise RuntimeError('Задача уже выполняется')
        _job.clear()
        _job.update(network=network,base=base,action=action,epochs=epochs,running=True,
                    stage='Подготовка',step=0,steps=1,started=datetime.now().isoformat(timespec='seconds'))
    if background:
        threading.Thread(target=run,args=(network,action,epochs,base),daemon=True).start()
    else:
        run(network,action,epochs,base)
    return dict(_job)


def overview(history):
    from . import diameter
    root = ROOT/'data/training'
    result = {}
    for key in NETWORKS:
        models = root/key/'models'
        run = next((r for r in history if r.get('network')==key and r.get('total')
                    and r.get('action')=='train' and not r.get('error')), {})
        result[key] = dict(saved=(models/'best.pt').is_file() or any(models.glob(f'{key}_*.pt')),
                           active=key=='digits' and (models/'digits_full.pt').is_file(),
                           run={k:run.get(k) for k in ('correct','total','baselines','documents','separate','activated')})
        if key=='digits' and run.get('model'):
            report = root/key/'results'/(Path(run['model']).stem+'.csv')
            result[key]['errors'] = dict(Counter(r['field'] for r in read_index(report)
                                                 if r['cnn']!=r['label']))
    state = diameter.training_status()
    metrics = state.get('result') or {}
    working = metrics if metrics.get('deployed') else metrics.get('previous') or {}
    with diameter.database() as db:
        reviewed,pending = db.execute('SELECT count(label),count(*) FILTER (WHERE label IS NULL AND score>=0) FROM samples').fetchone()
    result['diameter'] = dict(active=diameter.MODEL.is_file(),saved=(diameter.ROOT/'candidate.pt').is_file(),
                              real=working.get('real'),reviewed=reviewed,pending=pending,running=state['state']=='running')
    return result


def status(network=None):
    with _guard:
        job = dict(_job)
        history = HISTORY.read_text(encoding='utf8').splitlines() if HISTORY.exists() else []
        networks = [] if job['running'] else [describe(k) for k in NETWORKS]
    baseline = read_index(ROOT/'data/training/digits/results/digits_test.csv')
    experiment = dict(total=len(baseline),correct=sum(r['cnn']==r['label'] for r in baseline),
                      tiny=sum(r['tiny']==r['label'] for r in baseline),
                      documents=len({r['file'] for r in baseline}))
    runs = [json.loads(s) for s in reversed(history)]
    recent = [r for r in runs if network is None or r.get('network')==network][:12]
    last_digits = next((r for r in runs if r.get('network')=='digits' and r.get('total') and r.get('model')),None)
    return dict(job=job,versions=versions(),networks=networks,experiment=experiment,
                overview=overview(runs) if networks else None,history=recent,
                older_digits=last_digits if network in (None,'digits') and last_digits not in recent else None)


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('network',choices=NETWORKS)
    parser.add_argument('action',choices=['collect','train'])
    parser.add_argument('--epochs',type=int,default=24)
    parser.add_argument('--base',choices=versions())
    args = parser.parse_args()
    result = start(args.network,args.action,args.epochs,background=False,base=args.base)
    print(result)
    if result.get('error'):
        raise SystemExit(1)
