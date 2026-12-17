from pathlib import Path
from threading import Lock
import json, re
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from app.database.db import ROOT
INPUT=ROOT/'data/input'
TINY_REC=ROOT/'models/ppocrv6_tiny_cyrillic/inference.onnx'
_lock=Lock(); _engine=None; _base_engine=None; _numeric_engine=None
router=APIRouter(prefix='/ocr', tags=['ocr'])

def _get_engine():
    global _engine
    from rapidocr import RapidOCR, LangRec, ModelType, OCRVersion
    if _engine is None:
        params={
            'Rec.lang_type': LangRec.CYRILLIC,
            'Rec.model_type': ModelType.MOBILE,
            'Rec.ocr_version': OCRVersion.PPOCRV5,
            'Rec.rec_batch_num': 8,
            'Global.use_cls': False,
            'Global.text_score': 0.25,
            'EngineConfig.onnxruntime.intra_op_num_threads': 2,
            'EngineConfig.onnxruntime.inter_op_num_threads': 1,
        }
        if TINY_REC.is_file():
            params['Rec.model_path']=str(TINY_REC)
            params['Rec.rec_img_shape']=[3,48,640]
        _engine=RapidOCR(params=params)
    return _engine

def _get_base_engine():
    global _base_engine
    from rapidocr import RapidOCR, LangRec, ModelType, OCRVersion
    if _base_engine is None:
        params={
            'Global.use_det': False,
            'Global.use_cls': False,
            'Global.text_score': 0.25,
            'Rec.lang_type': LangRec.CYRILLIC,
            'Rec.model_type': ModelType.MOBILE,
            'Rec.ocr_version': OCRVersion.PPOCRV5,
            'Rec.rec_batch_num': 8,
            'EngineConfig.onnxruntime.intra_op_num_threads': 2,
            'EngineConfig.onnxruntime.inter_op_num_threads': 1,
        }
        if TINY_REC.is_file():
            params['Rec.model_path']=str(TINY_REC)
            params['Rec.rec_img_shape']=[3,48,640]
        _base_engine=RapidOCR(params=params)
    return _base_engine

def _get_numeric_engine():
    global _numeric_engine
    from rapidocr import RapidOCR, LangRec, ModelType, OCRVersion
    if _numeric_engine is None:
        params={
            'Global.use_det': False,
            'Global.use_cls': False,
            'Global.text_score': 0.25,
            'Rec.lang_type': LangRec.CYRILLIC,
            'Rec.model_type': ModelType.MOBILE,
            'Rec.ocr_version': OCRVersion.PPOCRV5,
            'Rec.rec_batch_num': 16,
            'EngineConfig.onnxruntime.intra_op_num_threads': 2,
            'EngineConfig.onnxruntime.inter_op_num_threads': 1,
        }
        _numeric_engine=RapidOCR(params=params)
    return _numeric_engine

def recognize(path: Path):
    with _lock:
        engine=_get_engine()
        result=engine(str(path))
    if result.txts is None: return []
    return [{'text':str(t),'score':float(s),'box':b.tolist() if hasattr(b,'tolist') else b} for t,s,b in zip(result.txts,result.scores,result.boxes)]

def _detect_pages(boxes, width, height):
    """Template/layout analyzer: find vertical sheet boundaries in a photo."""
    whole=[(0.0,float(width))]
    if width < height*1.15 or len(boxes)<2:
        return whole
    intervals=[]
    for b in boxes:
        xs=[float(p[0]) for p in b]
        intervals.append((min(xs),max(xs)))
    intervals.sort()
    merged=[]
    for a,z in intervals:
        if merged and a <= merged[-1][1]:
            merged[-1]=(merged[-1][0], max(merged[-1][1], z))
        else:
            merged.append((a,z))
    gaps=[]
    min_gap=max(12.0, width*0.02)
    for (_,b1),(a2,_) in zip(merged, merged[1:]):
        gap_start=max(0.0,b1); gap_end=min(float(width),a2)
        if gap_end-gap_start < min_gap: continue
        mid=(gap_start+gap_end)/2
        if width*0.35 <= mid <= width*0.65:
            gaps.append((gap_start,gap_end,gap_end-gap_start))
    if not gaps:
        return whole
    gaps.sort(key=lambda g:g[2], reverse=True)
    split=(gaps[0][0]+gaps[0][1])/2
    if split < width*0.25 or split > width*0.75:
        return whole
    return [(0.0,split),(split,float(width))]

def recognize_stream(path: Path, save_crops=False, crop_dir=None):
    from rapidocr.main import map_boxes_to_original
    with _lock:
        engine=_get_engine()
        ori_img=engine.load_img(str(path))
        img, op_record=engine.preprocess_img(ori_img)
        try:
            crops, det_res=engine.detect_and_crop(img, op_record)
        except Exception:
            yield {'type':'done','total':0}; return
        if det_res.boxes is None or not crops:
            yield {'type':'done','total':0}; return
        ori_h, ori_w=ori_img.shape[:2]
        mapped=map_boxes_to_original(det_res.boxes, op_record, ori_h, ori_w)
        boxes=mapped.tolist() if hasattr(mapped,'tolist') else mapped
        pages=_detect_pages(boxes, float(ori_w), float(ori_h))
        page_of=[]
        local_boxes=[]
        for b in boxes:
            xs=[float(p[0]) for p in b]; ys=[float(p[1]) for p in b]
            cx=(min(xs)+max(xs))/2
            pi=0
            for pidx,(a,_) in enumerate(pages):
                if cx >= a: pi=pidx
            page_of.append(pi)
            off=pages[pi][0]
            local_boxes.append([[float(p[0])-off,float(p[1])] for p in b])
        total=len(boxes)
        yield {'type':'start','total':total,'width':int(ori_w),'height':int(ori_h),
               'pages':[{'index':i,'width':int(z-a),'height':int(ori_h)} for i,(a,z) in enumerate(pages)]}
        page_lines=[]
        for pi in range(len(pages)):
            items=[]
            for i,b in enumerate(local_boxes):
                if page_of[i]!=pi: continue
                ys=[float(p[1]) for p in b]; xs=[float(p[0]) for p in b]
                items.append({'i':i,'y':sum(ys)/len(ys),'x':sum(xs)/len(xs),'h':max(1.0,max(ys)-min(ys))})
            items.sort(key=lambda t:(t['y'],t['x']))
            lines=[]
            for it in items:
                line=None
                for l in lines:
                    if abs(l['y']-it['y']) <= max(8, min(l['h'],it['h'])*0.5):
                        line=l; break
                if line is None:
                    lines.append({'y':it['y'],'h':it['h'],'items':[it]})
                else:
                    line['items'].append(it)
                    line['y']=sum(x['y'] for x in line['items'])/len(line['items'])
                    line['h']=max(line['h'],it['h'])
            lines.sort(key=lambda l:l['y'])
            for l in lines: l['items'].sort(key=lambda t:t['x'])
            ordered=[]
            for line in lines: ordered.extend(it['i'] for it in line['items'])
            page_lines.append(ordered)
        ordered_all=[idx for pl in page_lines for idx in pl]
        pos=0; scores_by_idx={}; pos_by_idx={}; text_by_idx={}
        for pi,ordered in enumerate(page_lines):
            chunks=[]; cur=[]
            for idx in ordered:
                if cur and len(cur)>=36:
                    chunks.append(cur); cur=[]
                cur.append(idx)
            if cur: chunks.append(cur)
            for chunk in chunks:
                chunk_crops=[crops[i] for i in chunk]
                if engine.use_cls:
                    try: chunk_crops,_=engine.cls_and_rotate(chunk_crops)
                    except Exception: pass
                txts=[]; scores=[]
                try:
                    rec_res=engine.recognize_txt(chunk_crops)
                    if rec_res.txts is not None: txts=list(rec_res.txts)
                    if rec_res.scores is not None: scores=list(rec_res.scores)
                except Exception:
                    pass
                for j,idx in enumerate(chunk):
                    pos+=1
                    txt=str(txts[j]) if j<len(txts) else ''
                    score=float(scores[j]) if j<len(scores) else 0.0
                    scores_by_idx[idx]=score; pos_by_idx[idx]=pos-1; text_by_idx[idx]=txt
                    crop_name=None
                    if save_crops and crop_dir is not None:
                        try:
                            import os
                            cn=f'crop_{idx}.jpg'
                            cp=os.path.join(crop_dir, cn)
                            cimg=crops[idx]
                            # cimg may be numpy array or PIL; use cv2 if available else PIL
                            try:
                                import cv2
                                cv2.imwrite(cp, cimg if cimg.ndim==3 else cimg)
                            except Exception:
                                from PIL import Image
                                if hasattr(cimg,'save'):
                                    cimg.save(cp)
                                else:
                                    Image.fromarray(cimg).save(cp)
                            crop_name=cn
                        except Exception:
                            crop_name=None
                    yield {'type':'block','index':pos-1,'total':total,'page':pi,
                           'block':{'text':txt,'score':score,'box':local_boxes[idx],'page':pi,'crop':crop_name}}
        header_y={}
        for idx,txt in text_by_idx.items():
            if txt.strip().lower()=='товар':
                pi=page_of[idx]; y0=min(float(p[1]) for p in local_boxes[idx])
                header_y[pi]=min(header_y.get(pi,1e9),y0)
        refine=[]
        for idx in ordered_all:
            pi=page_of[idx]; sc=float(scores_by_idx.get(idx,0.0))
            b=local_boxes[idx]; xs=[float(p[0]) for p in b]; ys=[float(p[1]) for p in b]
            x0=min(xs); y0=min(ys); w=max(xs)-x0
            pw=pages[pi][1]-pages[pi][0]
            hy=header_y.get(pi, float(ori_h)*0.1)
            is_name=(w>80 and x0 < min(330.0, pw*0.55) and y0 > hy+5)
            txt=(text_by_idx.get(idx) or '').strip()
            digits_only=''.join(ch for ch in txt if ch.isdigit())
            suspicious_number = (len(digits_only)>=4 and '.' not in txt and ',' not in txt and digits_only==txt.replace(' ',''))
            if sc<0.95 or is_name or suspicious_number: refine.append(idx)
        refined_tiny={}
        numeric_refine=[]
        for idx in refine:
            t=(text_by_idx.get(idx) or '').strip()
            xs=[float(p[0]) for p in local_boxes[idx]]
            if max(xs) < 80: continue  # row numbers in the left margin
            if float(scores_by_idx.get(idx,0.0)) >= 0.94: continue
            if re.fullmatch(r'-?[\d\s\u00A0.,]+', t) and any(ch.isdigit() for ch in t) and len(''.join(ch for ch in t if ch.isdigit()))<=12:
                numeric_refine.append(idx)
        if refine:
            yield {'type':'refining','total':len(refine)}
            try:
                base=_get_base_engine()
            except Exception:
                base=None
            if base is not None:
                step=12
                for start in range(0,len(refine),step):
                    batch=refine[start:start+step]
                    batch_crops=[]
                    for i in batch:
                        c=crops[i]
                        try:
                            import cv2
                            c=cv2.resize(c,(c.shape[1]*4,c.shape[0]*4),interpolation=cv2.INTER_CUBIC)
                        except Exception:
                            pass
                        batch_crops.append(c)
                    txts=[]; scores=[]
                    try:
                        rec_res=base.recognize_txt(batch_crops)
                        if rec_res.txts is not None: txts=list(rec_res.txts)
                        if rec_res.scores is not None: scores=list(rec_res.scores)
                    except Exception:
                        pass
                    for j,idx in enumerate(batch):
                        if j>=len(txts): continue
                        txt=str(txts[j])
                        if not txt.strip(): continue
                        pidx=pos_by_idx.get(idx)
                        if pidx is None: continue
                        score=float(scores[j]) if j<len(scores) else 0.0
                        refined_tiny[idx]=(txt,score)
                        # Only apply correction if it is better than the original
                        orig_score=float(scores_by_idx.get(idx,0.0))
                        if score < orig_score + 0.05 and orig_score >= 0.85:
                            continue
                        yield {'type':'correction','index':pidx,'page':page_of[idx],
                               'block':{'text':txt,'score':score,'box':local_boxes[idx],'page':page_of[idx],'crop':f'crop_{idx}.jpg' if save_crops else None}}
        # Numeric values: re-recognize several ways and vote, to fix digit misreads
        if numeric_refine:
            def _norm_num(v):
                s=str(v or '').strip()
                if not re.fullmatch(r'[\d\s\u00A0.,\-₸$]+', s) or not any(ch.isdigit() for ch in s): return None
                return ''.join(ch for ch in s if ch in '0123456789.,-')
            def _otsu6(c):
                try:
                    import cv2
                    g=cv2.cvtColor(c,cv2.COLOR_BGR2GRAY) if len(c.shape)==3 else c
                    r=cv2.resize(g,(g.shape[1]*6,g.shape[0]*6),interpolation=cv2.INTER_CUBIC)
                    _,th=cv2.threshold(r,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
                    return cv2.cvtColor(th,cv2.COLOR_GRAY2BGR)
                except Exception:
                    return c
            num_cands={idx:[] for idx in numeric_refine}
            for idx in numeric_refine:
                orig=_norm_num(text_by_idx.get(idx))
                if orig is not None: num_cands[idx].append((orig,float(scores_by_idx.get(idx,0.0))))
                if idx in refined_tiny:
                    t,s=refined_tiny[idx]; nt=_norm_num(t)
                    if nt is not None: num_cands[idx].append((nt,s))
            try:
                num_engine=_get_numeric_engine()
            except Exception:
                num_engine=None
            for start in range(0,len(numeric_refine),12):
                batch=numeric_refine[start:start+12]
                imgs=[crops[i] for i in batch]
                txts=[]; scores=[]
                if num_engine is not None:
                    try:
                        rec_res=num_engine.recognize_txt(imgs)
                        if rec_res.txts is not None: txts=list(rec_res.txts)
                        if rec_res.scores is not None: scores=list(rec_res.scores)
                    except Exception:
                        pass
                for j,idx in enumerate(batch):
                    if j<len(txts):
                        nt=_norm_num(txts[j])
                        if nt is not None: num_cands[idx].append((nt,float(scores[j]) if j<len(scores) else 0.0))
                # tiny model on binarized 6x crops
                otxts=[]; oscores=[]
                try:
                    base_eng=_get_base_engine()
                    rec_res=base_eng.recognize_txt([_otsu6(c) for c in imgs])
                    if rec_res.txts is not None: otxts=list(rec_res.txts)
                    if rec_res.scores is not None: oscores=list(rec_res.scores)
                except Exception:
                    pass
                for j,idx in enumerate(batch):
                    if j<len(otxts):
                        nt=_norm_num(otxts[j])
                        if nt is not None: num_cands[idx].append((nt,float(oscores[j]) if j<len(oscores) else 0.0))
            for idx in numeric_refine:
                cands=num_cands.get(idx) or []
                if not cands: continue
                groups={}
                for t,s in cands:
                    g=groups.setdefault(t,{'n':0,'max':0.0})
                    g['n']+=1; g['max']=max(g['max'],s)
                best=max(groups.items(), key=lambda kv:(kv[1]['n'], kv[1]['max']))[0]
                orig=_norm_num(text_by_idx.get(idx))
                if best==orig: continue
                pidx=pos_by_idx.get(idx)
                if pidx is None: continue
                bscore=groups[best]['max']
                yield {'type':'correction','index':pidx,'page':page_of[idx],
                       'block':{'text':best,'score':bscore,'box':local_boxes[idx],'page':page_of[idx],'crop':f'crop_{idx}.jpg' if save_crops else None}}
        yield {'type':'done','total':total}

def _allowed():
    return {p.name for p in INPUT.iterdir() if p.suffix.lower() in {'.jpeg','.jpg','.png'}}

@router.post('/recognize/{name}')
def recognize_image(name:str):
    if name not in _allowed(): raise HTTPException(404,'Файл не найден')
    try:
        return recognize(INPUT/name)
    except Exception as e:
        raise HTTPException(503,str(e))

@router.post('/recognize-stream/{name}')
def recognize_image_stream(name:str):
    if name not in _allowed(): raise HTTPException(404,'Файл не найден')
    path=INPUT/name
    def gen():
        try:
            for ev in recognize_stream(path):
                yield (json.dumps(ev,ensure_ascii=False)+'\n').encode('utf-8')
        except Exception as e:
            yield (json.dumps({'type':'error','detail':str(e)},ensure_ascii=False)+'\n').encode('utf-8')
    return StreamingResponse(gen(), media_type='application/x-ndjson', headers={'Cache-Control':'no-cache','X-Accel-Buffering':'no'})
