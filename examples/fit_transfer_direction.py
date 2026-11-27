"""Run public Atlas workers for conditional direction fitting and distribution calibration."""
import argparse
import json
import os
from pathlib import Path
import subprocess

from atlas_runtime.cooperative_lineage import digest


def read(path):
    return json.loads(Path(path).read_bytes())


def run(atlas,out,name,request,device):
    req=out/(name+"-request.json")
    req.write_text(json.dumps(request,ensure_ascii=False),encoding="utf8")
    with (out/(name+".ndjson")).open("w",encoding="utf8") as stream,(out/(name+".log")).open("w",encoding="utf8") as log:
        subprocess.run([atlas,"worker","--request-file",str(req),"--device",device],stdout=stream,stderr=log,check=True)
    reply=json.loads((out/(name+".ndjson")).read_bytes().splitlines()[-1])
    if "error" in reply:raise RuntimeError(reply["error"])
    value=reply["done"]["output"]["value"]
    (out/(name+".json")).write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    return value


def study(args):
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    previous=read(args.previous)
    base=dict(model=str(args.model.resolve()),fit={"path":str(args.fit.resolve())},fingerprint_chunk_bytes=262144)
    if args.method=="conditional":
        if args.handoff is None:raise ValueError("conditional direction fitting needs a measured mechanism handoff")
        legacy={k:previous[k] for k in ("axes","candidate","base_model_digest","candidate_edits_sha256")}
        request=dict(base,op="transfer_fit",legacy=legacy,microbatch=4,expand_parameter=True,max_coordinates=1024,
                     tile_elements=128,dense_fit=True)
        data=run(args.atlas,out,"fit",request,args.device)
        req=dict(request,op="transfer_direction",fit_readings=data,handoff=read(args.handoff),
                 selection={"path":str(args.selection.resolve())},solver_iterations=128,scales=[.25,.5,1.,2.,4.],
                 shortlist=12,recursion=dict(seed=823,depth=3,trials=26,virtual_trials=6),domains=["local","parent_parameters"])
        result=run(args.atlas,out,"direction",req,args.device)
    else:
        req=dict(base,op="transfer_calibration_fit",microbatch=6,token_rows=96,ridge_fraction=.2,
                 expected_parent_sha256=previous["expected_base_digest"],max_readout_error=.0001)
        data=run(args.atlas,out,"fit",req,args.device)
        request=dict(req,op="transfer_calibration",fit_readings=data,selection={"path":str(args.selection.resolve())},
                     previous=previous,previous_scales=[.0625,.25,1.],tile_elements=256,folds=4,se_multiple=1.96,
                     probe_docs=args.probe_documents,probe_seed=21943,scales=[.25,.5,1.,1.5,2.],
                     recursion=dict(depth=3,virtual_trials=5,trials=18,seed=7281),shortlist=13)
        first=run(args.atlas,out,"direction",request,args.device)
        request.pop("previous")
        request.update(repeated_prefix=dict(minimum_documents=12,prior_strength=12.,covariance_ridge=.05,fit_ridge=.03),
                       families=["prefix_conditional","prefix_marginal"],
                       recursion=dict(depth=3,virtual_trials=5,trials=11,seed=7281),shortlist=6)
        second=run(args.atlas,out,"prefix",request,args.device)
        candidates=[arm for arm in (first,second) if "selected" in arm]
        if not candidates:
            print(json.dumps({"status":"no_supported_direction","reports":str(out)}))
            return
        eligible=[c for c in candidates if c["eligible"]]
        result=min(eligible or candidates,key=lambda c:c["selected"]["selection"]["upper"])
    keys=["expected_base_digest","expected_weight_chain","expected_candidate_sha256","axes","candidate_point",
          "edits","selected","fit_receipt","selection_receipt","fit_readings_sha256"]
    candidate={k:result[k] for k in keys}
    candidate["selected_with_development_only"]=True
    (out/"candidate.json").write_text(json.dumps(candidate,indent=2)+"\n",encoding="utf8")
    print(json.dumps({"candidate":str(out/"candidate.json"),"digest":digest(candidate)},ensure_ascii=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method",choices=("conditional","calibration"))
    for name in ("model","fit","selection","previous","output"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--handoff",type=Path)
    parser.add_argument("--probe-documents",type=int,default=96)
    parser.add_argument("--atlas",default=os.environ.get("ATLAS_BIN","atlas"))
    parser.add_argument("--device",default="cpu")
    study(parser.parse_args())
