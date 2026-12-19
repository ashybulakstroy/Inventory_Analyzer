from pathlib import Path
from threading import Lock
import json, re
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from app.database.db import ROOT
from .retry import RetryCell, retry_cells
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

def _split_once(crop):
    import cv2, numpy as np
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if (hasattr(crop,'ndim') and crop.ndim == 3) else crop
    if gray.size == 0:
        return [crop]
    _, binimg = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    colsum = binimg.sum(axis=0)
    h = binimg.shape[0]
    med = float(np.median(colsum)) if colsum.size else 0.0
    thresh = max(1.0, med * 0.40)
    gaps = []
    start = None
    for x, s in enumerate(colsum):
        if s < thresh:
            if start is None:
                start = x
        else:
            if start is not None and x - start >= 3:
                gaps.append((start, x))
            start = None
    if start is not None and len(colsum) - start >= 3:
        gaps.append((start, len(colsum)))
    best = None
    for a, b in gaps:
        if a < 4 or b > len(colsum) - 4:
            continue
        if best is None or (b - a) > (best[1] - best[0]):
            best = (a, b)
    if best is None:
        return [crop]
    mid = (best[0] + best[1]) // 2
    left = crop[:, :mid]
    right = crop[:, mid:]
    if left.shape[1] < 4 or right.shape[1] < 4:
        return [crop]
    return [left, right]


def _image_split_crops(crop):
    parts = _split_once(crop)
    if len(parts) == 1:
        return parts
    out = []
    for p in parts:
        out.extend(_image_split_crops(p))
    return out


def _merge_spaces(tiny, base):
    """Transfer spacing from base OCR text onto tiny-model characters."""
    base = (base or '').strip().strip('[](){}')
    tiny = tiny or ''
    tiny_ns = [c for c in tiny if not c.isspace()]
    base_ns = [c for c in base if not c.isspace()]
    if not tiny_ns or len(tiny_ns) != len(base_ns):
        return None
    def norm(c):
        return '0' if c in '0OОоo©@Ø⌀' else c
    if ''.join(norm(c) for c in tiny_ns) != ''.join(norm(c) for c in base_ns):
        return None
    out = []
    ti = 0
    space_pending = False
    for bc in base:
        if bc.isspace():
            space_pending = True
            continue
        if ti >= len(tiny_ns):
            return None
        if space_pending and out and not out[-1].isspace():
            out.append(' ')
        out.append(tiny_ns[ti])
        ti += 1
        space_pending = False
    return ''.join(out)


def recognize(path: Path):
    # Consume the streaming pipeline so non-stream callers get the same
    # refinements (including space fixes) as the UI.
    blocks=[]
    for ev in recognize_stream(path):
        if ev.get('type')=='block':
            bi=ev.get('index')
            if not isinstance(bi,int):
                bi=len(blocks)
            while len(blocks)<=bi:
                blocks.append(None)
            blocks[bi]={'text':str(ev.get('block',{}).get('text','')),
                        'score':float(ev.get('block',{}).get('score',0.0)),
                        'box':ev.get('block',{}).get('box'),
                        'abs_box':ev.get('block',{}).get('abs_box'),
                        'page':ev.get('block',{}).get('page',ev.get('page',0))}
        elif ev.get('type')=='correction':
            bi=ev.get('index')
            if not isinstance(bi,int):
                continue
            while len(blocks)<=bi:
                blocks.append(None)
            cur=blocks[bi] or {}
            b=ev.get('block',{})
            blocks[bi]={'text':str(b.get('text',cur.get('text',''))),
                        'score':float(b.get('score',cur.get('score',0.0))),
                        'box':b.get('box',cur.get('box')),
                        'abs_box':b.get('abs_box',cur.get('abs_box')),
                        'page':b.get('page',ev.get('page',cur.get('page',0)))}
    out=[b for b in blocks if b]
    # Diameter pass (absolute coords) for non-stream result, best-effort.
    try:
        import cv2
        img=cv2.imread(str(path))
        from app.ocr.diameter import diameter
        for it in out:
            box=it.get('abs_box') or it['box']
            if not box: continue
            xs=[float(p[0]) for p in box]; ys=[float(p[1]) for p in box]
            bb=[min(xs),min(ys),max(xs),max(ys)]
            cell={'text':it['text'],'bbox':bb,'blocks':[{'text':it['text'],'bbox':bb}]}
            new=diameter(cell,img)
            if new and new!=it['text']:
                it['text']=new
    except Exception:
        pass
    return out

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

def _automatic_digits(image, pages, boxes, engine):
    # Decide before emitting any blocks, so fallback never duplicates rows.
    try:
        from .digit_check import read_digits, primary_cells, MODEL
        cells = read_digits(image, pages)
        if cells and not MODEL.is_file():
            return {}, dict(cells=[], accepted=0, error=True)
        primary = primary_cells(cells, boxes, image, engine) if cells else {}
        return primary, dict(cells=cells, model=MODEL.name, accepted=len(primary))
    except Exception:
        import logging
        logging.getLogger(__name__).exception('Digit CNN unavailable, using RapidOCR')
        return {}, dict(cells=[], accepted=0, error=True)


def recognize_stream(path: Path, save_crops=False, crop_dir=None, processing_id=None, fast=True):
    if not processing_id:
        import uuid
        processing_id = uuid.uuid4().hex
    from rapidocr.main import map_boxes_to_original
    try:
        import cv2
        _diam_img = cv2.imread(str(path))
    except Exception:
        _diam_img = None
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
        if len(pages)>1 and _diam_img is not None:
            # A horizontal table rule crossing the supposed split means one sheet.
            import numpy as np
            gray = cv2.cvtColor(_diam_img,cv2.COLOR_BGR2GRAY)
            kernel = np.ones((1,int(ori_w*.70)),np.uint8)
            rules = cv2.morphologyEx((gray<190).astype('uint8'),cv2.MORPH_OPEN,kernel,borderValue=0)
            if rules.any(axis=1).sum()>=3:
                pages=[(0.,float(ori_w))]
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
               'processing_id':processing_id,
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
        primary = {}
        digit_result = None
        if fast and _diam_img is not None:
            primary, digit_result = _automatic_digits(_diam_img, pages, boxes, engine)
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
                pending=[i for i in chunk if i not in primary]
                chunk_crops=[crops[i] for i in pending]
                if chunk_crops and engine.use_cls:
                    try: chunk_crops,_=engine.cls_and_rotate(chunk_crops)
                    except Exception: pass
                readings = {}
                if pending:
                    try:
                        result = engine.recognize_txt(chunk_crops)
                        if result.txts is not None:
                            for j,index in enumerate(pending):
                                score = float(result.scores[j]) if result.scores is not None and j<len(result.scores) else 0.
                                if j<len(result.txts):
                                    readings[index] = str(result.txts[j]),score
                    except Exception:
                        pass
                for idx in chunk:
                    pos+=1
                    txt,score = (primary[idx],0.) if idx in primary else readings.get(idx,('',0.))
                    try:
                        import cv2
                        from app.ocr.diameter import diameter
                        _box=boxes[idx]
                        _xs=[float(p[0]) for p in _box]; _ys=[float(p[1]) for p in _box]
                        _bb=[min(_xs),min(_ys),max(_xs),max(_ys)]
                        _cell={'text':txt,'bbox':_bb,'blocks':[{'text':txt,'bbox':_bb}]}
                        _new=diameter(_cell,_diam_img,processing_id,path.name) if idx not in primary else None
                        if _new and _new!=txt:
                            txt=_new
                    except Exception:
                        pass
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
                           'block':{'text':txt,'score':score,'box':local_boxes[idx],'abs_box':boxes[idx],'page':pi,'crop':crop_name}}
        header_y={}
        for idx,txt in text_by_idx.items():
            if txt.strip().lower()=='товар':
                pi=page_of[idx]; y0=min(float(p[1]) for p in local_boxes[idx])
                header_y[pi]=min(header_y.get(pi,1e9),y0)
        refine=[]
        for idx in ordered_all:
            if idx in primary:
                continue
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
                    batch_crops1=[]
                    for i in batch:
                        c=crops[i]
                        batch_crops1.append(c)
                        try:
                            import cv2
                            c=cv2.resize(c,(c.shape[1]*4,c.shape[0]*4),interpolation=cv2.INTER_CUBIC)
                        except Exception:
                            pass
                        batch_crops.append(c)
                    txts=[]; scores=[]
                    txts1=[]
                    try:
                        rec_res=base.recognize_txt(batch_crops)
                        if rec_res.txts is not None: txts=list(rec_res.txts)
                        if rec_res.scores is not None: scores=list(rec_res.scores)
                    except Exception:
                        pass
                    try:
                        rec_res1=base.recognize_txt(batch_crops1)
                        if rec_res1.txts is not None: txts1=list(rec_res1.txts)
                    except Exception:
                        pass
                    for j,idx in enumerate(batch):
                        if j>=len(txts): continue
                        base_txt=str(txts[j])
                        if j < len(txts1) and txts1[j]:
                            m4=_merge_spaces((text_by_idx.get(idx) or ''), base_txt)
                            m1=_merge_spaces((text_by_idx.get(idx) or ''), str(txts1[j]))
                            if m1 is not None and (m4 is None or m1.count(' ') > (m4 or '').count(' ')):
                                base_txt = str(txts1[j])
                        if not base_txt.strip(): continue
                        orig_txt0=(text_by_idx.get(idx) or '')
                        merged=_merge_spaces(orig_txt0, base_txt)
                        txt = merged if merged is not None else base_txt
                        # Image-based word splitting by vertical gaps.
                        try:
                            img_parts = _image_split_crops(crops[idx])
                            if len(img_parts) > 1:
                                rec = base.recognize_txt(img_parts)
                                if rec.txts:
                                    img_txt = ' '.join(str(t) for t in rec.txts)
                                    img_merged = _merge_spaces(orig_txt0, img_txt)
                                    if img_merged is not None and img_merged.count(' ') > orig_txt0.count(' '):
                                        txt = img_merged
                        except Exception:
                            pass
                        pidx=pos_by_idx.get(idx)
                        if pidx is None: continue
                        score=float(scores[j]) if j<len(scores) else 0.0
                        refined_tiny[idx]=(txt,score)
                        orig_txt=(text_by_idx.get(idx) or '')
                        orig_score=float(scores_by_idx.get(idx,0.0))
                        # Accept space-only fixes (same chars, different spacing) when the new text adds spaces inside words.
                        orig_compact=''.join(orig_txt.split())
                        new_compact=''.join(txt.split())
                        space_only = (orig_compact == new_compact and txt != orig_txt)
                        if space_only:
                            # Keep spaces in text-like blocks; ignore number formatting changes.
                            orig_has_letters=any(ch.isalpha() for ch in orig_txt)
                            new_has_more_spaces=txt.count(' ') > orig_txt.count(' ')
                            if not (orig_has_letters and new_has_more_spaces):
                                continue
                        else:
                            # Only apply correction if it is better than the original
                            if score < orig_score + 0.05 and orig_score >= 0.85:
                                continue
                        text_by_idx[idx]=txt
                        scores_by_idx[idx]=score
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
        if _diam_img is not None:
            try:
                from .name_cells import read_names
                headers = {page_of[i]: boxes[i] for i,t in text_by_idx.items()
                           if t.strip().lower() == 'товар'}
                names = read_names(_diam_img, headers, processing_id, path.name)
            except Exception:
                import logging
                logging.getLogger(__name__).exception('Name cell OCR failed')
                names = []
            yield {'type':'name_cells', 'cells':names}
            if digit_result is None:
                try:
                    from .digit_check import read_digits, MODEL
                    digit_result = (dict(cells=read_digits(_diam_img, pages), model=MODEL.name, accepted=0)
                                    if MODEL.is_file() else dict(cells=[], accepted=0, error=True))
                except Exception:
                    import logging
                    logging.getLogger(__name__).exception('Digit CNN unavailable')
                    digit_result = dict(cells=[], accepted=0, error=True)
            yield {'type':'digit_cells', 'fast':bool(primary), **digit_result}
        yield {'type':'done','total':total,'processing_id':processing_id}

def _allowed():
    return {p.name for p in INPUT.iterdir() if p.suffix.lower() in {'.jpeg','.jpg','.png'}}

@router.post('/recognize/{name}')
def recognize_image(name:str):

    if name not in _allowed(): raise HTTPException(404,'Файл не найден')
    try:
        return recognize(INPUT/name)
    except Exception as e:
        case_id = None
        try:
            from app.cases import add_case, collect_debug_info
            case = add_case(file=INPUT/name, reason=str(e), debug=collect_debug_info(e, stage='ocr', file=str(INPUT/name)), stage='ocr')
            case_id = case.id
        except Exception:
            pass
        detail = str(e)
        if case_id:
            detail = f"{detail} (кейс {case_id})"
        raise HTTPException(503, detail)

@router.post('/recognize-stream/{name}')
def recognize_image_stream(name:str, fast:bool=True, folder:str='input'):
    from app.web.parts import locate
    path=locate(folder,name)
    import uuid
    processing_id = uuid.uuid4().hex
    def gen():
        try:
            for ev in recognize_stream(path, processing_id=processing_id, fast=fast):
                yield (json.dumps(ev,ensure_ascii=False)+'\n').encode('utf-8')
        except Exception as e:
            case_id = processing_id
            try:
                from app.cases import add_case, collect_debug_info
                case = add_case(file=path, reason=str(e), debug=collect_debug_info(e, stage='ocr', file=str(path)), stage='ocr', case_id=processing_id)
                case_id = case.id
            except Exception:
                pass
            detail = str(e)
            if case_id:
                detail = f"{detail} (кейс {case_id})"
            yield (json.dumps({'type':'error','detail':detail,'processing_id':processing_id},ensure_ascii=False)+'\n').encode('utf-8')
    return StreamingResponse(gen(), media_type='application/x-ndjson', headers={'Cache-Control':'no-cache','X-Accel-Buffering':'no'})


@router.post('/retry/{name}')
def retry_ocr(name: str, cells: list[RetryCell]):
    import cv2
    if name not in _allowed():
        raise HTTPException(404, 'Image unavailable')
    if len(cells) > 96:
        raise HTTPException(400, 'Too many cells')
    with _lock:
        image = cv2.imread(str(INPUT/name))
        if image is None:
            raise HTTPException(400, 'Invalid image')
        return retry_cells(image, cells, _get_engine())
