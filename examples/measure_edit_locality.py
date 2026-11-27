"""Freeze identical-history target cohorts, then use the ordinary Atlas worker for physical trials."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import subprocess


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n",encoding="utf8")


def split_prefixes(path, max_length):
    """Choose by shared prefix support only. No target or model readout enters the ordering."""
    docs=sorted((json.loads(line) for line in path.read_bytes().splitlines()), key=lambda d:d["document"])
    if len({d["document"] for d in docs}) != len(docs):
        raise ValueError("duplicate document identifiers")
    counts=[defaultdict(Counter),defaultdict(Counter)]
    for i,doc in enumerate(docs):
        tokens=doc["tokens"]
        for length in range(1,min(len(tokens),max_length+1)):
            counts[i%2][tuple(tokens[:length])][tokens[length]]+=1
    both=set(counts[0]) & set(counts[1])
    if not both:
        return None
    # Prefer a genuinely shared longer prefix when its weaker half has equal support.
    key=max(sorted(both),key=lambda k:(min(c[k].total() for c in counts),len(k)))
    return {"prefix":list(key),"reference_weights":dict(counts[0][key]),
            "comparison_weights":dict(counts[1][key])}


def prepare(prior, dest, models, budget):
    dest.mkdir(parents=True,exist_ok=True)
    if (dest/"protocol.json").exists():
        raise ValueError("choose a new output directory for a different frozen panel")
    protocol={"horizon":2,"node_budget":budget,"probability_bits":44,"stop_ids":[],
              "target_radii":["0","1/20","1/4","1/2","1"],"models":{}}
    for label in models:
        directory=prior/"audit"/label
        source=directory/"bank-fixed-task.json"
        if not source.is_file():
            source=directory/"bank-task.json"
        attrs=json.loads(source.read_bytes())["steps"][0]["request"]
        req={k:attrs[k] for k in ("model","edit","fingerprint_chunk_bytes","tile_elements")}
        lineage={}
        cases=[]
        for path in sorted((prior/"tokens"/label).glob("*.jsonl")):
            if path.name=="documents.jsonl":
                continue
            row=split_prefixes(path,4)
            lineage[path.stem]={"source_sha256":checksum(path),"shared_prefix_found":row is not None}
            if row is not None:
                cases.append({"name":path.stem,**row})
        if not cases:
            raise ValueError("no repeated natural prefix across document halves")
        req.update({k:v for k,v in protocol.items() if k!="models"}, op="continuation_locality",cases=cases)
        task=dest/(label+"-request.json")
        save(task,req)
        protocol["models"][label]={"request_sha256":checksum(task),"prior_task_sha256":checksum(source),
                                   "materials":lineage,"cases":cases}
    save(dest/"protocol.json",protocol)


def execute(dest, label):
    protocol=json.loads((dest/"protocol.json").read_bytes())
    request=dest/(label+"-request.json")
    if checksum(request)!=protocol["models"][label]["request_sha256"]:
        raise ValueError("frozen request changed")
    with (dest/(label+".log")).open("w", encoding="utf8") as logs:
        raw=subprocess.check_output([os.environ["ATLAS_BIN"],"worker","--request-file",str(request),
                                     "--device","cpu"],stderr=logs)
    done=json.loads(raw.splitlines()[-1])["done"]
    if done["n_forward"]!=done["output"]["value"]["forward_calls"]:
        raise ValueError("inconsistent worker forward count")
    save(dest/(label+".json"),done["output"]["value"])


def prepare_tail(first, dest, draws, family_alpha):
    from fractions import Fraction
    dest.mkdir(parents=True,exist_ok=True)
    if (dest/"protocol.json").exists():
        raise ValueError("choose a fresh directory for this follow-up")
    primary=json.loads((first/"protocol.json").read_bytes())
    protocol={"models":{}, "selection":"largest deterministic interval width in each first-stage model",
              "family_alpha":str(Fraction(family_alpha)), "first_protocol_sha256":checksum(first/"protocol.json")}
    for label,entry in primary["models"].items():
        path=first/(label+"-request.json")
        if checksum(path)!=entry["request_sha256"]:
            raise ValueError("first-stage request identity changed")
        r=json.loads((first/(label+".json")).read_bytes())["cases"]
        def width(name):
            t=r[name]["continuation"]
            return Fraction(t["upper"]["fraction"])-Fraction(t["lower"]["fraction"])
        name=max(sorted(r),key=width)
        req=json.loads(path.read_bytes())
        if req["horizon"]!=2:
            raise ValueError("select a two-step initial study")
        tops=req.pop("node_budget")-1
        req["cases"]=[c for c in req["cases"] if c["name"]==name]
        req["tail_sampling"]=dict(top_count=tops,samples=draws,alpha=str(Fraction(family_alpha)/len(primary["models"])))
        task=dest/(label+"-request.json")
        save(task,req)
        protocol["models"][label]={"request_sha256":checksum(task),"initial_report_sha256":checksum(first/(label+".json")),
                                  "case":name,"top_count":tops,"draws":draws}
    save(dest/"protocol.json",protocol)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    sub=ap.add_subparsers(dest="command",required=True)
    p=sub.add_parser("prepare")
    p.add_argument("prior",type=Path);p.add_argument("dest",type=Path)
    p.add_argument("--models",nargs="+",required=True);p.add_argument("--node-budget",type=int,required=True)
    p=sub.add_parser("run");p.add_argument("dest",type=Path);p.add_argument("label")
    p=sub.add_parser("tail");p.add_argument("first",type=Path);p.add_argument("dest",type=Path)
    p.add_argument("--draws",required=True,type=int);p.add_argument("--family-alpha",required=True)
    a=ap.parse_args()
    if a.command=="prepare":
        prepare(a.prior.resolve(),a.dest.resolve(),a.models,a.node_budget)
    elif a.command=="tail":
        prepare_tail(a.first.resolve(),a.dest.resolve(),a.draws,a.family_alpha)
    else:
        execute(a.dest.resolve(),a.label)
