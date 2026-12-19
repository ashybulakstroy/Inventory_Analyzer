from pathlib import Path
import csv
import time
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


def fit(data, full=False, epochs=24, report=None, tag=None, base=None):
    torch.manual_seed(25)
    torch.set_num_threads(3)
    model = load(MODELS/base) if base else build()
    opt = torch.optim.AdamW(model.parameters(),lr=.0003 if base else .003)
    loss = torch.nn.CTCLoss(zero_infinity=True)
    rows, images = zip(*data)
    X = torch.from_numpy(np.stack(images))[:,None]
    train = torch.tensor([i for i,r in enumerate(rows) if full or r['split']=='train'])
    strings = [r['label'] for r in rows]
    lengths = torch.tensor(list(map(len,strings)))
    targets = torch.zeros(len(rows),int(lengths.max()),dtype=torch.long)
    for i,s in enumerate(strings):
        targets[i,:len(s)] = torch.tensor([ALPHABET.index(ch) for ch in s])
    start = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        if epoch in (15,21):
            opt.param_groups[0]['lr'] *= .35
        for idx in train[torch.randperm(len(train))].split(64):
            x = X[idx]
            x = (x + torch.randn_like(x)*.018).clamp(0,1)
            logits = model(x).permute(2,0,1).log_softmax(2)
            val = loss(logits,targets[idx],torch.full_like(idx,len(logits)),lengths[idx])
            opt.zero_grad()
            val.backward()
            opt.step()
        if report:
            report(epoch+1,epochs,'Обучение',loss=round(val.item(),5))
        if epoch%4==3:
            print(epoch+1,round(val.item(),4),round(time.perf_counter()-start,1),flush=True)
    tag = tag or ('full' if full else 'holdout')
    MODELS.mkdir(parents=True,exist_ok=True)
    torch.save(model.state_dict(), MODELS/f'digits_{tag}.pt')
    if not full:
        indices = [i for i,r in enumerate(rows) if r['split']=='test']
        predictions = predict(model,X[indices])
        test_file = 'digits_test.csv' if tag=='holdout' else f'digits_{tag}.csv'
        RESULTS.mkdir(parents=True,exist_ok=True)
        with (RESULTS/test_file).open('w',newline='',encoding='utf8') as out:
            writer = csv.writer(out)
            writer.writerow(['file','row','field','label','tiny','cnn'])
            for i,p in zip(indices,predictions):
                r = rows[i]
                writer.writerow([r['file'],r['row'],r['field'],r['label'],r['tiny'],p])
        hits=sum(strings[i]==p for i,p in zip(indices,predictions))
        print('exact',hits,len(indices))
        return dict(correct=hits,total=len(indices),accuracy=hits/len(indices))


if __name__=='__main__':
    fit(list(dataset()),full='--full' in sys.argv)

