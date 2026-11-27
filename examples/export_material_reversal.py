"""Summarize the two frozen policies' numerical routes, support and independent forecast errors."""
import argparse
import json
from pathlib import Path

import numpy as np

from examples.transfer_confirmation import freeze,read,sha


def export(root,path):
    directory=root/"reversal"
    shift=read(directory/"shift.json")
    compact={}
    for name,r in shift["comparisons"].items():
        important=sorted(r["leaves"],key=lambda k:-abs(r["leaves"][k]["components"]["total"]))[:6]
        compact[name]={**{k:v for k,v in r.items() if k!="leaves"},
                       "leaf_count":len(r["leaves"]),"largest_leaf_contributions":{k:r["leaves"][k] for k in important}}
    routes={}
    for model in ("source","smol","pythia"):
        data=read(directory/("routes-"+model+".json"))
        rng=np.random.default_rng(812335)
        docs=list(data["documents"].values()); ix=rng.integers(len(docs),size=(8192,len(docs)))
        result={}
        for col in ("paired","readout_only","upstream_only","interaction","symmetric_readout","symmetric_upstream"):
            x=np.asarray([d[col] for d in docs])
            result[col]=dict(mean=float(x.mean()),interval=np.quantile(x[ix].mean(1),[.025,.975]).tolist())
        routes[model]=dict(**data,equal_document=result)
    f=read(directory/"scipy-forecast.json")
    forecast={}
    for k,v in f["forecasts"].items():
        usage=list(item["usage"] for item in v["documents"].values())
        forecast[k]={**v,"mean_coverage":{metric:float(np.mean([u[metric] for u in usage])) for metric in usage[0]}}
    sources={r["document"]:r["source"] for line in (directory/"scipy-source.jsonl").read_bytes().splitlines() if (r:=json.loads(line))}
    freeze(path,dict(contrast="first policy is frozen mean-only selection; second policy is frozen worst-group selection; lower NLL is better",
           comparisons=compact,profiles_sha256=sha(directory/"shift.json"),routes=routes,
           challenge=dict(frozen=read(directory/"forecast-protocol.json"),sources=sources,
                   forecast_sha256=sha(directory/"scipy-forecast.json"),forecasts=forecast,
                   forecast_loss_arrays_loaded=f["loss_arrays_loaded"],score=read(directory/"scipy-score.json"),
                   targets=read(directory/"scipy-measured.json")["targets"]),
           commands="examples.material_reversal_challenge ROOT; examples.material_reversal_study study ROOT; examples.material_reversal_study challenge ROOT; examples.material_reversal_study routes ROOT --model KEY"))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    export(args.root.resolve(),args.output)
