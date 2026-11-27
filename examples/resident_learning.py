"""Prepare a single-load generation, training and recursive weight study for the native Agent."""
import argparse
import hashlib
import json
from pathlib import Path
import random


def _write(path, value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n",encoding="utf8")


def known_model(root):
    import torch
    from transformers import GPT2Config,GPT2LMHeadModel
    config=GPT2Config(vocab_size=12,n_embd=8,n_layer=1,n_head=2,n_positions=128,tie_word_embeddings=False,
                      attn_pdrop=0.,embd_pdrop=0.,resid_pdrop=0.,eos_token_id=11,bos_token_id=0)
    model=GPT2LMHeadModel(config)
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        model.lm_head.weight[:,0]=torch.tensor([1.,-1.]).repeat(6)
    model.save_pretrained(root)


def examples(kind,checkpoint,corpus):
    if kind=="analytic":
        # The last-layer bias x produces alternating +x and -x logits at every context.
        return [[i%10,(i+1)%10,(i+2)%10,2*(i%5)] for i in range(9)], [2,4,6]
    from transformers import AutoTokenizer
    raw=corpus.read_bytes()[:131072]
    if hashlib.sha256(raw).hexdigest()!="4e5d937c4892ef7223004156b391bb8c7dfb556d5c536f5bc4afb7bd7950df03":
        raise ValueError("supply the registered TinyStories validation slice")
    documents=list(dict.fromkeys(x.strip() for x in raw.split(b"<|endoftext|>")[:-1] if x.strip()))
    random.Random(7781).shuffle(documents)
    tokenizer=AutoTokenizer.from_pretrained(checkpoint,local_files_only=True)
    rows=[]
    for doc in documents:
        tokens=tokenizer.encode(doc.decode("utf8"),add_special_tokens=False)
        if len(tokens)>=22 and tokens[3:15] not in rows:
            rows.append(tokens[3:15])
        if len(rows)==10:
            break
    return rows[:9],rows[9][:6]


def prepare(kind,root,checkpoint=None,corpus=None):
    root=root.resolve()
    root.mkdir(parents=True,exist_ok=False)
    if kind=="analytic":
        checkpoint=root/"checkpoint"
        known_model(checkpoint)
    checkpoint=checkpoint.resolve()
    rows,prompt=examples(kind,checkpoint,corpus)
    param="transformer.ln_f.bias"
    axes=[dict(parameter=param,start=0,stop=1,scale=.5)]
    fit,validation=rows[:5],rows[5:]
    def refs(examples):
        return [dict(prefix=seq[:-1],target=seq[-1]) for seq in examples]
    def stream(name,examples,opposite=False):
        path=root/(name+".jsonl")
        with path.open("w",encoding="utf8") as f:
            for seq in examples:
                ids=list(seq)
                if opposite:
                    ids[-1]=(ids[-1]+1)%12
                row=dict(input_ids=ids,labels=[-100]*(len(ids)-1)+[ids[-1]],source="controlled" if kind=="analytic" else "story")
                f.write(json.dumps(row)+"\n")
        return {"path":str(path)}
    steps=[]
    def live(id,action,bindings=None,**kwargs):
        step=dict(id=id,request=dict(op="live",action=action,**kwargs))
        if bindings:
            step["bindings"]=bindings
        steps.append(step)
    def ref(step,pointer):
        return dict(step=step,pointer=pointer)
    live("open","open",session="boundary",model=str(checkpoint),input_ids=prompt,use_cache=True,
         fingerprint_chunk_bytes=262144,observe=dict(vocab_chunk_size=127 if kind=="analytic" else 1024))
    live("generate","step")
    observed=rows[-1][-1]
    live("base","peek",reference_token=observed,distribution_reference="capture",hash_logits=True)
    recursion=dict(trials=7,depth=3,virtual_trials=4,seed=53,tolerance=1e-6,
                   audit_points=[[-.25]],directory=str(root/"specimens"))
    scan=dict(method="recursive_edit",fit=refs(fit),validation=refs(validation),
              points=[[i] for i in (-2,-1,-.5,0,.5,1,2)],recursion=recursion,
              journal="disk",tile_elements=4,vocab_chunk=1024,commit=True)
    if kind=="analytic":
        scan["axes"]=axes
    else:
        scan["screen"]=dict(candidates=5,keep=1,block_elements=16,scale=.02,seed=842)
    if kind=="analytic":
        even=refs(validation)
        odd=[dict(prefix=r["prefix"],target=r["target"]+1) for r in even]
        guard=dict(groups=dict(even=even, odd=odd), prior=dict(even=.9,odd=.1),
                   radius_nats=.45,max_regression=0.)
        live("guarded","research",study=dict(scan,shift_guard=guard))
        live("coordinate","research",study=dict(method="reference_loss",
             objective=dict(kind="coordinate_mse",path=["logits"],coordinates=[0,1]),
             panel=[dict(inputs={"input_ids":[prompt]},target=[1.,-1.])]))
    scan["events_path"]=str(root/"search-events.ndjson")
    live("search","research",study=scan)
    live("changed","peek",reference_token=observed,distribution_reference="compare",hash_logits=True)
    policy=dict(method="prequential_compare",axes=axes,policies={"parent":[0.],"shifted":[.25]},
                tile_elements=4,vocab_chunk=1024,target=observed)
    live("score1","research",study=policy)
    live("advance","step",reference_token=observed)
    train=dict(method="stream_training",parameters=[param],step_sizes=[.03,.25,1.],
               storage_device="cpu",chunk_bytes=256,commit=True,train=stream("train",fit),
               validation=stream("validation",validation),linear_readout=dict(backbone="transformer",head="lm_head",
                   hidden=["last_hidden_state"],vocab_block=512,control=dict(input_ids=prompt,max_abs_error=1e-4)))
    if kind=="analytic":
        live("reject","research",study=dict(train,validation=stream("protected",validation,True)))
    live("train","research",study=train)
    live("next","peek",reference_token=rows[0][-1],hash_logits=True)
    live("score2","research",bindings={"/study/previous":ref("score1","/live/research/continuation")},
         study=dict(policy,target=rows[0][-1]))
    updated=dict(scan,commit=False,recursion=dict(recursion,seed=71),events_path=str(root/"revisit-events.ndjson"))
    updated.pop("screen",None)
    live("revisit","research",bindings={"/study/recursion/prior":ref("search","/live/research/recursion/specimen"),
                                       "/study/axes":ref("search","/live/research/axes")},study=updated)
    live("endtoken","step",reference_token=rows[0][-1])
    live("close","close")
    outputs={s["id"]:ref(s["id"],"/live") for s in steps if s["id"] not in ("open","close")}
    program=dict(op="compute_sequence",steps=steps,outputs=outputs,preload_limit=1,projection_storage="disk")
    _write(root/"program.json",program)
    _write(root/"task.json",dict(id="resident-"+kind,goal="在同一个驻留模型上测量、探索、核验和纠正参数",
                                 budget=1,steps=[dict(kind="worker",id="study",options={"device":"cpu"},request=program)]))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind",choices=["analytic","pretrained"])
    p.add_argument("directory",type=Path)
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--corpus",type=Path)
    a=p.parse_args()
    prepare(a.kind,a.directory,a.checkpoint,a.corpus)
