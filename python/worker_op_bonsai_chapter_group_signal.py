"""Calibrate one chapter-level human-fit signal for an entire rollout group."""
import json, math, statistics, hashlib
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import torch
from transformers import AutoModel,AutoTokenizer
from worker_inputs import required_device, required_list, required_text

_QWEN={}

def get_qwen(model_id, device):
    key=(model_id,device)
    if key not in _QWEN:
        _QWEN[key]=(AutoTokenizer.from_pretrained(model_id),
                    AutoModel.from_pretrained(model_id,dtype=torch.bfloat16).to(device).eval())
    return _QWEN[key]

def boot_median(x,seed=41,n=2000):
    rng=np.random.default_rng(seed);x=np.asarray(x,dtype=np.float64)
    samples=rng.choice(x,(n,len(x)),replace=True).median(axis=1)
    return {'median':float(np.median(x)),'ci95':[float(v) for v in np.quantile(samples,[.025,.975])],
            'se':float(np.std(samples,ddof=1))}

def _sentences(text):
    import re
    return [m.group().strip() for m in re.finditer(r'[^。！？\n]+[。！？]|[^。！？\n]+(?:\n\n+|$)',text) if len(m.group().strip())>=4]

def compute(manifest_path,out_path,calibration_chapters,bootstrap_samples,embedding_model,device,source_dir,calibration_states,embedding_cache=None,group_episodes=None,calibration_layers=None):
    manifest=json.loads(Path(manifest_path).read_text(encoding='utf-8'))
    cal_dir=Path(calibration_states)
    source=Path(source_dir)
    tok,model=get_qwen(embedding_model,device)
    cache_root=None if embedding_cache is None else Path(embedding_cache)
    if cache_root is not None:
        cache_root.mkdir(parents=True,exist_ok=True)
    @torch.no_grad()
    def embed(texts):
        texts=list(texts)
        hs=[hashlib.sha256(t.encode('utf-8')).hexdigest() for t in texts]
        out=[None]*len(texts); todo=[]; idx=[]
        for i,h in enumerate(hs):
            f=None if cache_root is None else cache_root/h[:2]/(h+'.npy')
            if f is not None and f.is_file():
                out[i]=np.load(f)
            else:
                todo.append(texts[i]); idx.append(i)
        if todo:
            vecs=[]
            for st in range(0,len(todo),16):
                b=tok(todo[st:st+16],padding=True,truncation=True,max_length=256,return_tensors='pt').to(model.device)
                h=model(**b).last_hidden_state;ix=b['attention_mask'].sum(1)-1
                vecs.append(torch.nn.functional.normalize(h[torch.arange(h.size(0),device=h.device),ix].float(),dim=-1).cpu().numpy())
            vecs=np.concatenate(vecs).astype(np.float32)
            for j,i in enumerate(idx):
                out[i]=vecs[j]
                if cache_root is not None:
                    f=cache_root/hs[i][:2]/(hs[i]+'.npy'); f.parent.mkdir(parents=True,exist_ok=True)
                    np.save(f,vecs[j])
        return np.stack(out).astype(np.float32)
    qx=[];qy=[];hy=[];hx=[];cal_layers=None;sel=None;n_layers=0
    for ch in calibration_chapters:
        human=(source/f'ch_{int(ch):04d}.txt').read_text(encoding='utf-8-sig')
        ht=_sentences(human); qh=embed(ht)
        hp=np.load(cal_dir/f'ch{int(ch):02d}-human-conditioned.npz')
        gp=np.load(cal_dir/f'ch{int(ch):02d}-generated-conditioned.npz')
        if cal_layers is None:
            cal_layers=[int(x) for x in hp['layers']]
            sel=[cal_layers.index(int(x)) for x in (calibration_layers or cal_layers)]
            n_layers=len(sel)
            hx=[[] for _ in range(n_layers)]
        gh=gp['states'].reshape(len(gp['states']),len(cal_layers),-1);hh=hp['states'].reshape(len(hp['states']),len(cal_layers),-1)
        qg=embed(list(map(str,gp['sentence_texts'])))
        qx.extend(qh);qy.extend([1]*len(qh));qx.extend(qg);qy.extend([0]*len(qg))
        hy.extend([1]*len(hh));hy.extend([0]*len(gh))
        for li,src in enumerate(sel):
            hx[li].extend(hh[:,src,:]);hx[li].extend(gh[:,src,:])
    qx=np.asarray(qx);qy=np.asarray(qy);hy=np.asarray(hy)
    qscale=StandardScaler().fit(qx);qclf=LogisticRegression(max_iter=2000,class_weight='balanced').fit(qscale.transform(qx),qy)
    hs=[]
    for li in range(n_layers):
        x=np.asarray(hx[li]);sc=StandardScaler().fit(x);cl=LogisticRegression(max_iter=2000,class_weight='balanced').fit(sc.transform(x),hy);hs.append((sc,cl))
    from scipy.spatial.distance import cdist
    refz=np.load(manifest['human_reference_state']); reftexts=list(map(str,refz['sentence_texts']))
    refq=embed(reftexts); ref_layers=[int(x) for x in refz['layers']]; refh=refz['states'].reshape(len(refz['states']),len(ref_layers),-1)
    if len(ref_layers)!=n_layers: raise ValueError(f'human reference has {len(ref_layers)} layers, calibration has {n_layers}')
    def proximity(x,y):
        d=cdist(x,y,'cosine'); return float((np.mean(np.max(1.-d,axis=1))+np.mean(np.max(1.-d,axis=0)))/2)
    cands=[]; reprs={}
    for c in manifest['candidates']:
        if not c['deliverable']:
            cands.append({'episode':c['episode'],'deliverable':False,'signal':None})
            continue
        z=np.load(c['path']);texts=list(map(str,z['sentence_texts']));q=embed(texts);z_layers=[int(x) for x in z['layers']];h=z['states'].reshape(len(z['states']),len(z_layers),-1)
        if len(z_layers)!=n_layers: raise ValueError(f'candidate {c["episode"]} has {len(z_layers)} layers, calibration has {n_layers}')
        reprs[c['episode']]={'q':q,'h':h}
        qlog=qclf.decision_function(qscale.transform(q));hlog=np.median(np.stack([cl.decision_function(sc.transform(h[:,li,:])) for li,(sc,cl) in enumerate(hs)]),axis=0)
        rng=np.random.default_rng(1900+len(cands));n=len(qlog);block=max(3,int(np.sqrt(n)))
        def boot(vals):
            med=[]
            for _ in range(int(bootstrap_samples)):
                starts=rng.integers(0,n,size=math.ceil(n/block));idx=np.concatenate([(s+np.arange(block))%n for s in starts])[:n]
                med.append(float(np.median(vals[idx])))
            return {'median':float(np.median(vals)),'ci95':[float(v) for v in np.quantile(med,[.025,.975])],'se':float(np.std(med,ddof=1))}
        qb=boot(qlog);hb=boot(hlog);joint=min(qb['median'],hb['median']);lo=min(qb['ci95'][0],hb['ci95'][0]);hi=min(qb['ci95'][1],hb['ci95'][1])
        raw=float(math.tanh(joint/2));stable=raw if lo>0 else min(0.,raw) if hi<0 else 0.
        cands.append({'episode':c['episode'],'deliverable':True,'control':c.get('control'),'segments':n,'qwen':qb,'bonsai':hb,'joint_log_odds':joint,'joint_ci95':[lo,hi],'signal':stable})
    human=next(x for x in cands if x.get('control')=='human_reference');wrong=next(x for x in cands if x.get('control')=='wrong_book')
    # Target-conditioned chapter distribution alignment, measured independently in each representation space.
    hfit={}
    for c in cands:
        if not c['deliverable']: continue
        r=reprs[c['episode']]; qfit=proximity(r['q'],refq)
        layer_fit=[proximity(r['h'][:,li,:],refh[:,li,:]) for li in range(n_layers)]
        c['target_fit']={'qwen':qfit,'bonsai_layers':layer_fit,'bonsai':float(np.median(layer_fit))}
    qhuman=human['target_fit']['qwen']; qwrong=wrong['target_fit']['qwen']
    bhuman=human['target_fit']['bonsai']; bwrong=wrong['target_fit']['bonsai']
    direction={'human_reference_qwen_fit':qhuman,'wrong_book_qwen_fit':qwrong,
       'human_reference_bonsai_fit':bhuman,'wrong_book_bonsai_fit':bwrong,
       'human_above_wrong_both_spaces':qhuman>qwrong and bhuman>bwrong,
       'passes':qhuman>qwrong and bhuman>bwrong}
    for c in cands:
        if not c['deliverable']: continue
        q=c['target_fit']['qwen'];b=c['target_fit']['bonsai']
        qcal=(q-qwrong)/(qhuman-qwrong) if qhuman!=qwrong else 0.0
        bcal=(b-bwrong)/(bhuman-bwrong) if bhuman!=bwrong else 0.0
        c['target_fit']['qwen_calibrated'] = float(qcal)
        c['target_fit']['bonsai_calibrated'] = float(bcal)
        c['signal']=float(min(qcal,bcal)) if direction['passes'] else 0.0
    rollouts=[x for x in cands if x.get('control') is None]
    hpass=all(x['qwen']['median']>0 and x['bonsai']['median']>0 for x in [human])
    wfail=all(x['qwen']['median']<0 and x['bonsai']['median']<0 for x in [wrong])
    # group-relative signal is calculated only among delivered candidate chapters; empty outcomes receive a centered negative baseline.
    vals=[x['signal'] if x['deliverable'] else -1.0 for x in rollouts];mean=float(np.mean(vals))
    for x,v in zip(rollouts,vals):x['group_advantage']=float(v-mean)
    chapter=int(manifest.get('chapter') or 19)
    report={'schema':'atlas.bonsai.chapter_group_signal/1','chapter':chapter,'calibration_chapters':list(map(int,calibration_chapters)),
      'heldout_chapter':[chapter],'group_episodes':[x['episode'] for x in rollouts],'candidates':cands,'direction_check':direction,'group_mean':mean,
      'training_admission':direction['passes'],'bootstrap_samples':int(bootstrap_samples),
      'embedding_model':embedding_model,'device':device,'embedding_cache':None if cache_root is None else str(cache_root),
      'signal_rule':'whole-chapter target-conditioned bidirectional nearest-neighbor distribution fit in Qwen and Bonsai spaces; calibrated between human and wrong-book chapter controls; min across spaces; group-relative advantage; no sentence-level credit'}
    Path(out_path).write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return report

operation_description = "为整组 rollout 校准并给出每章的「像不像人写」信号（含自助法区间与组内相对优势），同时检查人写参照确实强于错书参照。"
operation_when_not = "它要句向量模型和既有校准捕获：没有那批状态就不要用；它按章给信号，不做逐句打分。embedding_model、device、source_dir、calibration_states 必须显式给出——缺任何一项都直接报错，不回落本机模型目录、GPU、书稿目录或捕获目录。"

operation_effect='read'
operation_ports={'output':'application/json'}
operation_required=['manifest_path','output_path','calibration_chapters','bootstrap_samples','embedding_model','device','source_dir','calibration_states']
operation_goals=['calculate stable whole-chapter human-fit signals with bootstrap uncertainty and group-relative advantages','check wrong-book control ordering before training admission']
operation_port_gap='The chapter group is the evaluation unit. Sentence samples estimate a chapter distribution; they are never independently rewarded.'
def op_bonsai_chapter_group_signal(worker,req,emit_observation=None):
    payload=req.get('request',req)
    embedding_model=required_text(payload,'embedding_model','句向量模型目录或 hub id')
    device=required_device(payload)
    source_dir=required_text(payload,'source_dir','人写章节文本目录（ch_%04d.txt）')
    calibration_states=required_text(payload,'calibration_states','逐章状态捕获目录')
    embedding_cache=payload.get('embedding_cache')
    if embedding_cache is not None and not str(embedding_cache).strip():
        raise ValueError("embedding_cache 给了就必须是非空路径；不需要缓存就省略这个键")
    result=compute(required_text(payload,'manifest_path','rollout 清单路径'),
                   required_text(payload,'output_path','信号文件落盘路径'),
                   [int(chapter) for chapter in required_list(payload,'calibration_chapters','校准章号')],
                   int(payload['bootstrap_samples']),
                   embedding_model,device,source_dir,calibration_states,embedding_cache,
                   payload.get('group_episodes'),payload.get('calibration_layers'))
    return [{'done':{'output':{'schema':'application/json','value':{k:v for k,v in result.items() if k!='candidates'}},'signal_artifact':payload['output_path'],'device':device,'n_forward':0}}]


if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--manifest',required=True);ap.add_argument('--out',required=True)
    ap.add_argument('--calibration',required=True);ap.add_argument('--bootstrap',type=int,required=True)
    ap.add_argument('--embedding-model',required=True);ap.add_argument('--device',required=True)
    ap.add_argument('--source-dir',required=True);ap.add_argument('--calibration-states',required=True)
    ap.add_argument('--embedding-cache',default=None)
    a=ap.parse_args()
    print(json.dumps(compute(a.manifest,a.out,[int(x) for x in a.calibration.split(',')],a.bootstrap,
                             a.embedding_model,a.device,a.source_dir,a.calibration_states,a.embedding_cache),
                     ensure_ascii=False,indent=2))
