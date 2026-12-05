"""Calibrate chapter-held-out human-fit signals in Bonsai and Qwen representation spaces."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from sklearn.preprocessing import StandardScaler
from worker_inputs import required_device, required_text

def load_input(manifest_path,embedding_model,device):
    import torch
    from transformers import AutoModel,AutoTokenizer
    manifest=json.loads(Path(manifest_path).read_text(encoding='utf-8'))
    tokenizer=AutoTokenizer.from_pretrained(embedding_model)
    model=AutoModel.from_pretrained(embedding_model,dtype=torch.bfloat16).to(device).eval()
    @torch.no_grad()
    def embed(texts):
        result=[]
        for start in range(0,len(texts),16):
            batch=tokenizer(texts[start:start+16],padding=True,truncation=True,max_length=256,return_tensors='pt').to(model.device)
            h=model(**batch).last_hidden_state
            pos=batch['attention_mask'].sum(1)-1
            z=torch.nn.functional.normalize(h[torch.arange(h.shape[0],device=h.device),pos].float(),dim=-1)
            result.append(z.cpu().numpy())
        return np.concatenate(result).astype(np.float32)
    rows=[]
    for key,entry in manifest['chapters'].items():
        row={'chapter':int(key)}
        for kind in ('human','generated'):
            item=entry[kind]
            z=np.load(item['path'])
            states=z['states'].astype(np.float32)
            texts=[str(x) for x in z['sentence_texts']]
            qwen=embed(texts)
            row[kind]={'states':states.reshape(len(states),len(z['layers']),-1),
                       'texts':texts,'qwen':qwen,'layers':z['layers'].tolist()}
        rows.append(row)
    return manifest,rows

def _fit_scale(train_x,train_y):
    scale=StandardScaler().fit(train_x)
    return scale,scale.transform(train_x),scale.transform(train_y)

def _kdist(x,reference,k=5):
    d=cdist(x,reference,'cosine')
    return np.partition(d,min(k-1,d.shape[1]-1),axis=1)[:,:min(k,d.shape[1])].mean(axis=1)

def evaluate(manifest_path,out_path,train_chapters,heldout_chapters,ridge_alpha,embedding_model,device):
    manifest,rows=load_input(manifest_path,embedding_model,device)
    by={r['chapter']:r for r in rows}; train=[by[int(c)] for c in train_chapters]; test=[by[int(c)] for c in heldout_chapters]
    layers=train[0]['human']['states'].shape[1]
    q_train=np.concatenate([r['human']['qwen'] for r in train])
    q_bridge=[]; reports=[]; signal_rows=[]; classifier_metrics={}
    q_class=[]; h_class=[[] for _ in range(layers)]
    q_labels=[]; q_groups=[]
    for r in rows:
        for kind,label in [('human',1),('generated',0)]:
            q_class.extend(r[kind]['qwen']); q_labels.extend([label]*len(r[kind]['qwen'])); q_groups.extend([r['chapter']]*len(r[kind]['qwen']))
            for li in range(layers): h_class[li].extend(r[kind]['states'][:,li,:])
    train_labels=[]; train_q=[]; train_h=[[] for _ in range(layers)]
    test_labels=[]; test_q=[]; test_h=[[] for _ in range(layers)]; test_groups=[]
    for r in rows:
        split=(train_labels,train_q,train_h) if r['chapter'] in set(map(int,train_chapters)) else (test_labels,test_q,test_h)
        labels,qs,hs=split
        if r['chapter'] not in set(map(int,train_chapters)) and r['chapter'] not in set(map(int,heldout_chapters)):
            continue
        for kind,label in [('human',1),('generated',0)]:
            labels.extend([label]*len(r[kind]['qwen']));qs.extend(r[kind]['qwen'])
            if labels is test_labels: test_groups.extend([r['chapter']]*len(r[kind]['qwen']))
            for li in range(layers): hs[li].extend(r[kind]['states'][:,li,:])
    train_labels=np.asarray(train_labels);test_labels=np.asarray(test_labels)
    train_q=np.asarray(train_q);test_q=np.asarray(test_q)
    qscaler=StandardScaler().fit(train_q)
    qclf=LogisticRegression(max_iter=2000,class_weight='balanced').fit(qscaler.transform(train_q),train_labels)
    qpred=qclf.predict_proba(qscaler.transform(test_q))[:,1]
    classifier_metrics['qwen']={'heldout_auc':float(roc_auc_score(test_labels,qpred)),
        'heldout_balanced_accuracy':float(balanced_accuracy_score(test_labels,qpred>=.5)),
        'human_mean_probability':float(qpred[test_labels==1].mean()),'generated_mean_probability':float(qpred[test_labels==0].mean())}
    qheld_logits=qclf.decision_function(qscaler.transform(test_q))
    for li in range(layers):
        tr=np.asarray(train_h[li]);te=np.asarray(test_h[li]); scaler=StandardScaler().fit(tr)
        clf=LogisticRegression(max_iter=2000,class_weight='balanced').fit(scaler.transform(tr),train_labels)
        pred=clf.predict_proba(scaler.transform(te))[:,1]
        classifier_metrics[f'bonsai_layer_{li}']={'layer':int(train[0]['human']['layers'][li]),
            'heldout_auc':float(roc_auc_score(test_labels,pred)),
            'heldout_balanced_accuracy':float(balanced_accuracy_score(test_labels,pred>=.5)),
            'human_mean_probability':float(pred[test_labels==1].mean()),'generated_mean_probability':float(pred[test_labels==0].mean())}
        # Build a separate human-only bridge for every tapped layer.
        hfit=np.concatenate([r['human']['states'][:,li,:] for r in train]);qfit=q_train
        hs=StandardScaler().fit(hfit); qs=StandardScaler().fit(qfit)
        bridge=Ridge(alpha=float(ridge_alpha)).fit(hs.transform(hfit),qs.transform(qfit))
        layer_eval=[]
        for r in test:
            for kind in ('human','generated'):
                x=r[kind]['states'][:,li,:];y=r[kind]['qwen'];err=bridge.predict(hs.transform(x))-qs.transform(y)
                layer_eval.append({'chapter':r['chapter'],'kind':kind,'rmse':float(np.sqrt(np.mean(err**2))),
                                   'per_segment_rmse':np.sqrt(np.mean(err**2,axis=1))})
        q_bridge.append({'layer':int(train[0]['human']['layers'][li]),
                         'human_rmse':float(np.mean([x['rmse'] for x in layer_eval if x['kind']=='human'])),
                         'generated_rmse':float(np.mean([x['rmse'] for x in layer_eval if x['kind']=='generated']))})
        for chapter in heldout_chapters:
            r=by[int(chapter)];h=r['human']['states'][:,li,:];g=r['generated']['states'][:,li,:]
            h=h/(np.linalg.norm(h,axis=1,keepdims=True)+1e-8);g=g/(np.linalg.norm(g,axis=1,keepdims=True)+1e-8)
            hdist=cdist(h,h,'cosine'); np.fill_diagonal(hdist,np.inf)
            hbase=np.partition(hdist,min(5,len(h)-2),axis=1)[:,:min(6,len(h)-1)].mean(axis=1)
            gdist=_kdist(g,h,k=6)
            # Store the distance contrast for each generated segment, calibrated to same-chapter human density.
            metric={'chapter':int(chapter),'layer':int(train[0]['human']['layers'][li]),
                    'human_self_knn_mean':float(hbase.mean()),'generated_to_human_knn_mean':float(gdist.mean()),
                    'generated_distance_percentile':float(np.mean([np.mean(hbase<=d) for d in gdist]))}
            reports.append(metric)
    # Joint segment signals use the unanimous lower log-odds across Qwen and each Bonsai layer.
    offset=0
    for r in test:
        ng=len(r['generated']['qwen']); nh=len(r['human']['qwen'])
        # The test arrays are ordered by chapter, then human/generated.
        chapter_idx=np.where(np.asarray(test_groups)==r['chapter'])[0]
        start=int(chapter_idx[0]); gen_start=start+nh
        qlog=qheld_logits[gen_start:gen_start+ng]
        layer_logs=[]
        for li in range(layers):
            tr=np.asarray(train_h[li]);te=np.asarray(test_h[li]); scaler=StandardScaler().fit(tr)
            clf=LogisticRegression(max_iter=2000,class_weight='balanced').fit(scaler.transform(tr),train_labels)
            layer_logs.append(clf.decision_function(scaler.transform(te[gen_start:gen_start+ng])))
        hlog=np.median(np.stack(layer_logs),axis=0)
        joint=np.minimum(qlog,hlog)
        signal_rows.append({'chapter':r['chapter'],'segments':[{'index':i,'text':r['generated']['texts'][i],
            'qwen_human_log_odds':float(qlog[i]),'bonsai_human_log_odds':float(hlog[i]),
            'joint_conservative_log_odds':float(joint[i]),'token_advantage':float(np.tanh(joint[i]/2.0))}
            for i in range(ng)]})
    report={'schema':'atlas.bonsai.cross_space_human_fit/1','model':manifest['model'],
        'embedding_model':embedding_model,'device':device,'train_chapters':list(map(int,train_chapters)),'heldout_chapters':list(map(int,heldout_chapters)),
        'layers':train[0]['human']['layers'],'ridge_alpha':float(ridge_alpha),'heldout_source_separation':classifier_metrics,
        'cross_space_bridge':q_bridge,'same_chapter_density':reports,'signals':signal_rows,
        'reading':'A held-out source-classifier log-odds is the segment signal. The joint signal takes the lower log-odds across Qwen and the median Bonsai taps, so a positive signal requires agreement. Spaces are never directly cosine-compared. This is source-distribution fitting, not a universal literary-quality judgment.'}
    Path(out_path).write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return report

operation_description = "在留出章上校准人拟信号：句向量语义空间与模型隐层空间分别拟合，只在两边一致时才给逐段信号。"
operation_when_not = "它要可用的句向量模型和明确的留出章划分：没有留出章就没有一致信号可报；跨空间只靠拟合桥接，不做直接余弦比较。embedding_model 与 device 必须显式给出——缺任何一项都直接报错，不回落本机模型目录，也不默认占用 GPU。"

operation_effect='write'
operation_ports={'inputs':{'corpus':{'schema':'application/json','required':True}},'output':'application/json'}
operation_required=['input_manifest','output_path','train_chapters','heldout_chapters','ridge_alpha','embedding_model','device']
operation_goals=['calibrate chapter-held-out human-fit signals in Bonsai hidden-state and Qwen semantic spaces','derive segment-level training signals from independent agreement between native representation spaces']
operation_port_gap='Consumes real sentence text and Bonsai layer captures, fits on designated training chapters, evaluates held-out chapters, and writes a per-segment signal artifact.'

def op_bonsai_representation_fit(worker,req,emit_observation=None):
    payload=req.get('request',req)
    embedding_model=required_text(payload,'embedding_model','句向量模型目录或 hub id')
    device=required_device(payload)
    input_manifest=required_text(payload,'input_manifest','输入清单路径')
    result=evaluate(input_manifest,payload['output_path'],payload['train_chapters'],payload['heldout_chapters'],payload['ridge_alpha'],embedding_model,device)
    return [{'done':{'output':{'schema':'application/json','value':{k:v for k,v in result.items() if k!='signals'}},
                     'signal_artifact':payload['output_path'],'device':device,'n_forward':0}}]


if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--manifest',required=True);ap.add_argument('--out',required=True)
    ap.add_argument('--train',required=True);ap.add_argument('--heldout',required=True);ap.add_argument('--ridge-alpha',type=float,required=True)
    ap.add_argument('--embedding-model',required=True);ap.add_argument('--device',required=True)
    a=ap.parse_args();r=evaluate(a.manifest,a.out,[int(x) for x in a.train.split(',')],[int(x) for x in a.heldout.split(',')],a.ridge_alpha,a.embedding_model,a.device)
    print(json.dumps({k:r[k] for k in ('heldout_source_separation','cross_space_bridge','same_chapter_density')},ensure_ascii=False,indent=2))
