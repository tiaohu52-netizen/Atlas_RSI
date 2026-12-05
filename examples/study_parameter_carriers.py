"""Factor a registered tied-row edit on frozen documents, including separate physical row knockouts."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from examples.transfer_confirmation import freeze, read, sha


def prepare(directory, checkpoint, panels, candidate):
    directory=directory.resolve()
    directory.mkdir(exist_ok=True,parents=True)
    edit=read(candidate)
    fields=("expected_base_digest","expected_candidate_sha256","axes","candidate_point")
    focus=read(Path(__file__).resolve().parents[1]/"fixtures/specimen_lab/evidence/transfer-prefix-policy.json")["policy"]
    sites=sorted(rule[0]["value"] for rule in focus["rules"])
    positions=sorted({i+j for i in sites for j in (-1,0,1)} | {2,8,12,20,30,40,55,64})
    request=dict(op="parameter_carriers",model=str(checkpoint.resolve()),edit={k:edit[k] for k in fields},
        focus_positions=sites,positions=positions,position_offset=1,logit_tolerance=.0002,
        fingerprint_chunk_bytes=262144,tile_elements=64,vocab_chunk=4096,seed=812734,
        panels={name:{"path":str((panels/(name+".jsonl")).resolve())} for name in ("fit","selection")},
        panel_documents={"fit":48,"selection":96},row_knockouts=4,knockout_documents=48,
        recursion=dict(panel="fit",documents=4,levels=[-1,-.5,0,.5,1],audit_points=[[-.5,.5]],
                       trials=12,depth=3,virtual_trials=6,seed=34921,repeat_tolerance=1e-8))
    if edit.get("model_binding",{}).get("norm"):
        request["binding"]={"norm":edit["model_binding"]["norm"]}
    freeze(directory/"request.json",request)
    freeze(directory/"task.json",dict(id="tied-parameter-carriers",goal="核对共享行的输入、读出、交互与轨迹",
            budget=1,steps=[dict(id="study",kind="worker",options={"device":"cpu"},request=request)]))


def compact(report,checkpoint):
    from collections import defaultdict
    from tokenizers import Tokenizer
    tokens=Tokenizer.from_file(str(checkpoint/"tokenizer.json"))
    r=read(report)
    result={k:v for k,v in r.items() if k not in ("panels","geometry")}
    g=r["geometry"]
    result["geometry"]={k:v for k,v in g.items() if k not in ("row_ids","row_displacement_norms")}
    rids=g["row_ids"]
    vocab={rid:tokens.decode([rid],skip_special_tokens=False) for rid in rids}
    result["selected_row_tokens"]={str(rid):vocab[rid] for rid in r["row_knockout_design"]}
    result["raw_report_sha256"]=sha(report)
    result["panels"]={}
    for label,raw in r["panels"].items():
        by=defaultdict(list)
        for row in raw["rows"]:by[row["length"]].append(row)
        extra={}
        for p,rows in by.items():
            values=raw["mean_readout_nll_by_row"][r["positions"].index(p)]
            assert math.isclose(sum(values),raw["summary"][str(p)]["readout_nll_delta"],abs_tol=2e-7)
            order=sorted(range(len(values)),key=lambda i:abs(values[i]),reverse=True)
            witnesses={}
            for kind,key_fn in (("same_prefix",lambda x:x["prefix_sha256"]),("same_target",lambda x:x["target"])):
                buckets=defaultdict(list)
                for row in rows:buckets[key_fn(row)].append(row)
                pairs=[]
                for subset in buckets.values():
                    lo=min(subset,key=lambda x:x["physical_nll_delta"])
                    hi=max(subset,key=lambda x:x["physical_nll_delta"])
                    if lo["physical_nll_delta"]<0<hi["physical_nll_delta"]:
                        pairs.append((hi["physical_nll_delta"]-lo["physical_nll_delta"],lo,hi))
                keep=("document","prefix_sha256","target","physical_nll_delta")
                if pairs:
                    _,lo,hi=max(pairs,key=lambda t:t[0])
                    witnesses[kind]=dict(groups_with_both_signs=len(pairs),
                                          examples=[{k:x[k] for k in keep} for x in (lo,hi)])
            extra[str(p)]=dict(unique_prefixes=len({x["prefix_sha256"] for x in rows}),
                 edited_target_fraction=sum(x["target_row_edited"] for x in rows)/len(rows),
                 dominant_readout_rows=[dict(id=rids[i],token=vocab[rids[i]],mean_nll_contribution=values[i])
                                        for i in order[:4]],opposite_sign_witnesses=witnesses)
        comparisons={}
        for p in r["focus_positions"]:
            c={n:{x["document"]:x for x in by[n]} for n in (p-1,p,p+1)}
            rng=np.random.default_rng(814201)
            for field in ("physical_nll_delta","readout_nll_delta","input_nll_delta","entropy","hidden_displacement"):
                diff=np.array([x[field]-.5*(c[p-1][doc][field]+c[p+1][doc][field]) for doc,x in c[p].items()])
                boot=rng.choice(diff,(2048,len(diff)),replace=True).mean(1)
                comparisons.setdefault(str(p),{})[field]=dict(center_minus_neighbors=float(diff.mean()),
                    paired_interval=np.quantile(boot,[.025,.975]).tolist())
        result["panels"][label]=dict(summary=raw["summary"],by_position=extra,matched_documents=comparisons)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="phase",required=True)
    p=sub.add_parser("prepare")
    for k in ("directory","checkpoint","panels","candidate"):p.add_argument(k,type=Path)
    p=sub.add_parser("compact")
    for k in ("report","checkpoint","evidence"):p.add_argument(k,type=Path)
    a=parser.parse_args()
    if a.phase=="prepare":prepare(a.directory,a.checkpoint,a.panels,a.candidate)
    else:
        a.evidence.write_text(json.dumps(compact(a.report,a.checkpoint),indent=2,ensure_ascii=False)+"\n",encoding="utf8")
