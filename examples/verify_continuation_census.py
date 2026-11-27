"""Freeze a complete vocabulary-square enumeration and compare its row integrals to sampled studies."""
import argparse
import json
import math
import os
from pathlib import Path
import random
import subprocess

import numpy as np

from examples.measure_edit_locality import checksum,save


def prepare(study,label,dest,batch,vocab_limit,controls,seed,tied_route_tolerance=None):
    if (dest/"request.json").exists():
        raise ValueError("choose a new census destination")
    tail=study/"tail"
    old=json.loads((tail/(label+"-request.json")).read_bytes())
    case,=old["cases"]
    req={k:old[k] for k in ("model","edit","tile_elements","fingerprint_chunk_bytes")}
    # Vocabulary size comes from the independent, completed first-stage dense read.
    initial=json.loads((study/"locality"/(label+".json")).read_bytes())["cases"][case["name"]]["continuation"]
    size=initial["alphabet_size"]
    extra=[t["suffix"][0] for t in initial["trace"] if t["suffix"]]
    uniform=random.Random(seed).sample(range(size),controls)
    req.update(op="two_step_census",prefix=case["prefix"],first_token_batch=batch,max_paths=vocab_limit,
               single_row_controls=sorted(set(uniform+extra)),integrals_path=str(dest.resolve()/"integrals.npz"))
    if tied_route_tolerance is not None:
        req["tied_routes"]={"max_reconstructed_score_error":tied_route_tolerance}
    dest.mkdir(parents=True,exist_ok=True)
    save(dest/"request.json",req)
    save(dest/"protocol.json",{"request_sha256":checksum(dest/"request.json"),"label":label,"case":case["name"],
          "tail_result_sha256":checksum(tail/(label+".json")),"first_result_sha256":checksum(study/"locality"/(label+".json")),
          "uniform_controls":uniform,"top_overlap_controls":extra,"seed":seed,
          "scope":"individual and batched native kernels compared on declared controls; numerical identity on unobserved singleton forwards untested"})


def execute(study,dest):
    protocol=json.loads((dest/"protocol.json").read_bytes())
    task=dest/"request.json"
    if checksum(task)!=protocol["request_sha256"]:
        raise ValueError("census request identity changed")
    label,name=protocol["label"],protocol["case"]
    paths=[study/"locality"/(label+".json"),study/"tail"/(label+".json")]
    if [checksum(p) for p in paths]!=[protocol["first_result_sha256"],protocol["tail_result_sha256"]]:
        raise ValueError("reference experiment changed")
    with (dest/"stderr.log").open("w",encoding="utf8") as log:
        raw=subprocess.check_output([os.environ["ATLAS_BIN"],"worker","--request-file",str(task),"--device","cpu"],stderr=log)
    census=json.loads(raw.splitlines()[-1])["done"]["output"]["value"]
    primary,secondary=(json.loads(p.read_bytes())["cases"][name]["continuation"] for p in paths)
    tail=secondary["tail_sampling"]
    paths_count=census["ordered_two_token_paths"]
    v=census["vocabulary"]
    arr=census["first_token_integrals"]
    if paths_count!=v*v or checksum(Path(arr["path"]))!=arr["sha256"]:
        raise ValueError("incomplete enumeration or damaged independent row integrals")
    with np.load(arr["path"],allow_pickle=False) as f:
        p,q=f["root_parent"],f["root_edited"]
        absolute=f["child_joint_l1"]
        if absolute.shape!=(v,) or np.any(absolute<0):
            raise ValueError("invalid child L1 integral")
        full=math.fsum(absolute)/2
        base=math.fsum(abs(p-q))/2
        m=np.minimum(p,q)
        delta=(absolute-abs(p-q))/2
        trace=primary["trace"]
        expanded=[row["suffix"][0] for row in trace if row["suffix"]]
        lo=base+sum(delta[expanded]);hi=lo+math.fsum(m)-sum(m[expanded])
        top=tail["top_indices"]
        mass=math.fsum(m)-sum(m[top])
        counts={int(i):w for i,w in tail["observed_tail_counts"].items()}
        mean=sum(w*delta[i]/m[i] for i,w in counts.items())/tail["samples"]
        estimate=base+sum(delta[top])+mass*mean
    if full!=census["joint_tv"]:
        raise ValueError("full TV cannot be reproduced from individual integrals")
    ci=[v["value"] for v in tail["confidence_interval"]]
    result={"census":census,"first_interval":[primary["lower"]["value"],primary["upper"]["value"]],
            "same_branches_batched_interval":[lo,hi],"single_prefix_sampling_estimate":tail["point_estimate"],
            "same_draws_batched_estimate":estimate,"single_prefix_sampling_interval":ci,
            "batched_census_inside_single_prefix_interval":ci[0]<=full<=ci[1],
            "absolute_sample_estimation_error_relative_to_census":abs(full-tail["point_estimate"])}
    save(dest/"report.json",result)
    print(json.dumps({k:v for k,v in census.items() if k not in ("single_row_controls","first_token_integrals")},ensure_ascii=False))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    subs=ap.add_subparsers(dest="action",required=True)
    p=subs.add_parser("prepare")
    p.add_argument("study",type=Path);p.add_argument("label");p.add_argument("dest",type=Path)
    p.add_argument("--batch",type=int,required=True);p.add_argument("--max-paths",type=int,required=True)
    p.add_argument("--controls",type=int,required=True);p.add_argument("--seed",type=int,required=True)
    p.add_argument("--tied-route-tolerance",type=float)
    p=subs.add_parser("run");p.add_argument("study",type=Path);p.add_argument("dest",type=Path)
    a=ap.parse_args()
    if a.action=="prepare":
        prepare(a.study.resolve(),a.label,a.dest.resolve(),a.batch,a.max_paths,a.controls,a.seed,a.tied_route_tolerance)
    else:
        execute(a.study.resolve(),a.dest.resolve())
