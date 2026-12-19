from pathlib import Path
import csv
from .control import EarlyStopping, fingerprint
import sys
import cv2
import numpy as np
import torch
from app.training.digits import ALPHABET, build, prepare, predict, load

ROOT = Path(__file__).resolve().parents[2]
TRAINING = ROOT/'data/training/digits'
MODELS = TRAINING/'models'
RESULTS = TRAINING/'results'


def dataset(index=TRAINING/'cells.csv'):
    from .dataset import list_images
    images = {p.name:p for p in list_images(ROOT/'data')}
    images.update({p.name:p for p in list_images(ROOT/'data/archive')})
    cache = {}
    with index.open(encoding='utf8') as stream:
        for row in csv.DictReader(stream):
            name = row['file']
            if name not in cache:
                cache[name] = cv2.imread(str(images[name]), 0)
            x,y,r,b = map(int,row['box'].split())
            yield row, prepare(cache[name][y:b,x:r])


def split_cells(rows, images):
    keys = [fingerprint(x) for x in images]
    docs = sorted({r['file'] for r in rows if r['split']=='train'})
    if not docs:
        raise ValueError('Нет обучающих ведомостей')
    held = set(docs[::5]) if len(docs)>1 else set()
    training = [i for i,r in enumerate(rows) if r['split']=='train']
    if held:
        valid = [i for i in training if rows[i]['file'] in held]
    else:
        chosen = set(sorted({keys[i] for i in training})[::5])
        valid = [i for i in training if keys[i] in chosen]
    reserved = {keys[i] for i in valid}
    training = [i for i in training if keys[i] not in reserved]
    reserved.update(keys[i] for i in training)
    test = [i for i,r in enumerate(rows) if r['split']=='test' and keys[i] not in reserved]
    if not training or not valid or not test:
        raise ValueError('Недостаточно разных ячеек для обучения, валидации и проверки')
    return training,valid,test


def fit(data, full=False, epochs=24, report=None, tag=None, base=None):
    torch.manual_seed(25)
    torch.set_num_threads(3)
    model = load(MODELS/base) if base else build()
    opt = torch.optim.AdamW(model.parameters(),lr=.0003 if base else .003)
    loss = torch.nn.CTCLoss(zero_infinity=True)
    rows, images = zip(*data)
    X = torch.from_numpy(np.stack(images))[:,None]
    training,valid,indices = split_cells(rows,images)
    train = torch.tensor(training)
    strings = [r['label'] for r in rows]
    lengths = torch.tensor(list(map(len,strings)))
    targets = torch.zeros(len(rows),int(lengths.max()),dtype=torch.long)
    for i,s in enumerate(strings):
        targets[i,:len(s)] = torch.tensor([ALPHABET.index(ch) for ch in s])
    control = EarlyStopping(model,opt)

    def objective(idx, inputs):
        logits = model(inputs).permute(2,0,1).log_softmax(2)
        return loss(logits,targets[idx],torch.full_like(idx,len(logits)),lengths[idx])

    @torch.no_grad()
    def evaluate(net, ids):
        net.eval()
        return [v for chunk in torch.tensor(ids).split(64) for v in predict(net,X[chunk])]

    def hits(values, ids):
        return sum(strings[i]==p for i,p in zip(ids,values))

    for epoch in range(epochs):
        model.train()
        total = 0.
        for idx in train[torch.randperm(len(train))].split(64):
            x = X[idx]
            val = objective(idx,(x + torch.randn_like(x)*.018).clamp(0,1))
            opt.zero_grad()
            val.backward()
            opt.step()
            total += val.item()*len(idx)
        with torch.no_grad():
            model.eval()
            error = sum(objective(idx,X[idx]).item()*len(idx)
                        for idx in torch.tensor(valid).split(64))/len(valid)
            accuracy = hits(evaluate(model,valid),valid)/len(valid)
        stop = control.step(total/len(train),error,accuracy)
        if report:
            report(epoch+1,epochs,'Обучение',loss=total/len(train),**control.stats())
        if stop:
            break
    control.restore()
    predictions = evaluate(model,indices)
    correct = hits(predictions,indices)
    MODELS.mkdir(parents=True,exist_ok=True)
    active = MODELS/'digits_full.pt'
    best = MODELS/'best.pt'
    baselines = {p.name:hits(evaluate(load(p),indices),indices)
                 for p in [active,best]+([MODELS/base] if base else []) if p.exists()}
    previous = max(baselines.values(),default=None)
    improved = previous is None or correct>previous
    tag = tag or ('full' if full else 'holdout')
    if tag=='full' and (correct<baselines.get('best.pt',0) or correct<=baselines.get(active.name,-1)):
        tag='candidate'
    torch.save(model.state_dict(), MODELS/f'digits_{tag}.pt')
    if improved:
        torch.save(model.state_dict(),best)
    if not full:
        test_file = 'digits_test.csv' if tag=='holdout' else f'digits_{tag}.csv'
        RESULTS.mkdir(parents=True,exist_ok=True)
        with (RESULTS/test_file).open('w',newline='',encoding='utf8') as out:
            writer = csv.writer(out)
            writer.writerow(['file','row','field','label','tiny','cnn'])
            for i,p in zip(indices,predictions):
                r = rows[i]
                writer.writerow([r['file'],r['row'],r['field'],r['label'],r['tiny'],p])
    return dict(correct=correct,total=len(indices),accuracy=correct/len(indices),
                previous=previous,baselines=baselines,improved=improved,separate=True,
                validation=len(valid),**control.stats())


if __name__=='__main__':
    fit(list(dataset()),full='--full' in sys.argv)

