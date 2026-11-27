"""Prepare and execute a multi-target demand query against a supplied causal checkpoint and corpus."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import time

def read(path):
    return json.loads(Path(path).read_bytes())


def save(path,doc):
    path.write_text(json.dumps(doc,ensure_ascii=False,allow_nan=False,indent=2)+"\n",encoding="utf8")


def prepare(directory,model,panel,head,length,tag):
    from tokenizers import Tokenizer
    from transformers import AutoConfig
    directory.mkdir(exist_ok=True,parents=True)
    config=AutoConfig.from_pretrained(model,local_files_only=True)
    tok=Tokenizer.from_file(str(model/"tokenizer.json"))
    doc=json.loads(panel.read_bytes().splitlines()[0])
    tokens=doc["tokens"][:length]
    if len(tokens)!=length:
        raise ValueError("choose a document with the requested prefix length")
    groups={}
    for label,symbols in (("punct",[".",",","?","!",";",":"]),("digits",list("0123456789"))):
        indices=[]
        for s in symbols:
            ids=tok.encode(s,add_special_tokens=False).ids
            if len(ids)!=1 or tok.decode(ids,skip_special_tokens=False)!=s:
                raise ValueError(f"cannot bind the requested token event {s!r}")
            indices.append(ids[0])
        groups[label]=indices
    definition={"groups":groups,"remainder":"other","chunk_size":1024}
    goals={"schema":"atlas.partition_goal/1","probabilities":{"punct":.2,"digits":.1,"other":.7},
           "tolerance":1e-11,"max_iterations":1500}
    root={"module":"","source":"output","path":["logits"]}
    n=len(tokens)
    v=config.vocab_size
    width=config.hidden_size
    views={"partition":{"schema":"atlas.partition_odds/1","consumer":dict(root,project={"name":"partition_odds","options":definition}),
                        "retained_bytes":n*2*8},
           "whole_scores":{"schema":"atlas.vocabulary_logits/1","consumer":dict(root,retain="values"),
                           "pointer":"/values","retained_bytes":n*v*(config.dtype.itemsize if config.dtype is not None else 4)},
           "spectrum":{"schema":"atlas.activation_spectrum/1","consumer":{"module":head,"source":"input","path":["args",0],
                        "project":{"name":"activation_spectrum","options":{"center_rows":True}}},
                       "retained_bytes":min(n,width)*8}}
    raw={"kwargs":{"input_ids":{"$tensor":{"dtype":"int64","values":[tokens]}},"use_cache":False},
         "model":str(model),"cache":{"root":str(directory/"forward-cache"),"max_bytes":1048576}}
    spec="atlas.activation_spectrum/1"
    low="atlas.lowrank_bound_request/1"
    rn="atlas.randnla_bound_request/1"
    assemblies={"approximation":{"schema":low,"template":{"norm":"frobenius","rank_budget":2},
                    "fields":{"/spectrum":{"product":spec,"schema":spec,"pointer":"/singular_values"}}},
                "randomized":{"schema":rn,"template":{"k":2,"oversampling":2},
                    "fields":{"/singular_values":{"product":spec,"schema":spec,"pointer":"/singular_values"}}}}
    query={"id":tag,"goal":"Share one physical prefix across activation geometry and counterfactual output distributions","budget":20,
           "derive":{"inputs":{"atlas.partition_goal/1":{"schema":"atlas.partition_goal/1","value":goals},
                               "atlas.partition_definition/1":{"schema":"atlas.partition_definition/1","value":definition}},
                     "sources":{"prefix":{"request":raw,"options":{"device":"cpu"},"views":views}},
                     "assemblies":assemblies,"targets":["atlas.partition_mean_tv/1","atlas.partition_max_tv/1",
                       "atlas.partition_mean_kl/1","atlas.partition_shift/1","atlas.lowrank_bound/1","atlas.randnla_bound/1"],
                     "limits":{"source_calls":1,"retained_bytes":n*2*8+min(n,width)*8}}}
    save(directory/"research.json",query)
    save(directory/"provenance.json",dict(document=doc["document"],prefix=tokens,panel_sha256=sha256(panel.read_bytes()).hexdigest(),
        tokenizer_sha256=sha256((model/"tokenizer.json").read_bytes()).hexdigest(),head=head,
        input_source=str(panel),model=str(model),vocabulary=v,hidden_width=width))


def invoke(directory,native=False):
    r=read(directory/"research.json")
    binary=os.environ["ATLAS_BIN"]
    def command(args,logname):
        with (directory/(logname+".stderr")).open("wb") as stderr:
            raw=subprocess.check_output([binary,*args],stderr=stderr)
        return raw
    if native:
        plan=json.loads(command(["agent","derive",str(directory/"research.json"),"--json"],"plan"))
    else:
        request={"op":"derive_program","research":r}
        save(directory/"compile.json",request)
        rows=command(["worker","--request-file",str(directory/"compile.json")],"plan")
        plan=json.loads(rows.splitlines()[-1])["done"]["output"]["value"]
    save(directory/"plan.json",plan)
    if plan["plan"]["status"]!="ready":
        raise ValueError(str(plan["plan"])[:1800])
    save(directory/"task.json",plan["program"])
    file="research.json" if native else "task.json"
    runner=directory/"task-root"
    args=["agent","research",str(directory/file),"--root",str(runner),"--json"]
    save(directory/"started.json",json.loads(command(args,"start")))
    task=runner/"tasks"/sha256(r["id"].encode()).hexdigest()/"task.json"
    deadline=time.monotonic()+1200
    while time.monotonic()<deadline:
        record=read(task)
        steps=record["steps"]
        states=[(s.get("attempts") or [{}])[-1].get("status") for s in steps]
        if len(steps)==len(plan["program"]["steps"]) and all(s=="ready" for s in states):
            break
        if any(s in ("error","failed","needs_input","needs_backend","unavailable","undetermined") for s in states):
            raise RuntimeError([(step["id"],(step.get("attempts") or [{}])[-1].get("error"),status,
                                 (step.get("attempts") or [{}])[-1].get("issues")) for step,status in zip(steps,states)])
        time.sleep(.4)
    else:
        raise TimeoutError(f"unfinished task: {task}")
    attempts=[s["attempts"][-1] for s in steps]
    def worker_value(attempt):
        return json.loads(Path(attempt["artifact"]).read_bytes().splitlines()[-1])["done"]
    result=worker_value(attempts[-1])["output"]["value"]
    measurements={}
    for a in attempts:
        if a["request"].get("kind")=="worker":
            done=worker_value(a)
            measurements[a["request"]["id"]]=dict(op=a["request"]["request"]["op"],n_forward=done.get("n_forward"))
    save(directory/"result.json",result)
    save(directory/"attempts.json",dict(task=str(task),steps=measurements,bindings={s["id"]:a["binding"] for s,a in zip(steps,attempts)}))
    print(r["id"],"steps",len(steps), "forwards",sum(x["n_forward"] for x in measurements.values()))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="action",required=True)
    q=sub.add_parser("prepare")
    q.add_argument("directory",type=Path);q.add_argument("model",type=Path);q.add_argument("panel",type=Path)
    q.add_argument("--head",required=True);q.add_argument("--length",required=True,type=int);q.add_argument("--tag",required=True)
    q=sub.add_parser("run");q.add_argument("directory",type=Path);q.add_argument("--native",action="store_true")
    a=p.parse_args()
    if a.action=="prepare":
        prepare(a.directory.resolve(),a.model.resolve(),a.panel.resolve(),a.head,a.length,a.tag)
    else:
        invoke(a.directory.resolve(),a.native)
