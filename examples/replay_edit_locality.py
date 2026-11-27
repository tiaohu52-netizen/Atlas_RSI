"""Independent physical replay with literal parameter writes, dense softmax and L1 on cylinders."""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import log_softmax, softmax
import torch

from atlas_runtime.adapters.hf_generic import HFGenericAdapter
from atlas_runtime.model_identity import state_sha256
from examples.measure_edit_locality import checksum, save


@torch.no_grad()
def run(directory, label, tolerance):
    request=directory/(label+"-request.json")
    protocol=json.loads((directory/"protocol.json").read_bytes())["models"][label]
    if checksum(request)!=protocol["request_sha256"]:
        raise ValueError("frozen request identity differs")
    req=json.loads(request.read_bytes())
    report=json.loads((directory/(label+".json")).read_bytes())
    model=HFGenericAdapter().load(req["model"],device="cpu").model.eval()
    expected=req["edit"]["expected_base_digest"]
    if state_sha256(model,req["fingerprint_chunk_bytes"])!=expected:
        raise ValueError("loaded model differs from the physical reference")
    named=dict(model.named_parameters(remove_duplicate=False))
    blocks=[]
    for axis,t in zip(req["edit"]["axes"],req["edit"]["candidate_point"],strict=True):
        view=named[axis["parameter"]].view(-1)[axis["start"]:axis["stop"]]
        original=view.clone()
        delta=torch.tensor(axis["direction"], dtype=torch.float64)*float(t*axis.get("scale",1))
        blocks.append((view,original,(original.double()+delta).to(original.dtype)))

    results={}
    try:
        for case in req["cases"]:
            receipt=report["cases"][case["name"]]
            heads={}
            observed={}
            root=None
            full_count=0
            targets=[]
            event_paths=protocol.get("continuations",[])
            event_p=event_q=0.
            for row in receipt["rows"]:
                suffix=tuple(row["suffix"])
                if suffix in observed or len(suffix)>1:
                    raise ValueError("replay requires unique recorded two-step conditionals")
                ids=torch.tensor([case["prefix"]+list(suffix)])
                pair=[]
                for j,arm in enumerate(("parent","edited")):
                    for view,*variants in blocks:
                        view.copy_(variants[j])
                    z=model(input_ids=ids,use_cache=False).logits[0,-1].double().cpu().numpy()
                    if hashlib.sha256(z.astype("<f8").tobytes()).hexdigest()!=row[arm+"_scores_sha256"]:
                        raise ValueError(f"full score row differs at {case['name']} {suffix} {arm}")
                    pair.append(softmax(z))
                    if not suffix:
                        heads[arm]=log_softmax(z)
                    full_count+=1
                if not suffix:
                    root=tuple(pair)
                    if "reference_weights" in case:
                        for field in ("reference_weights","comparison_weights"):
                            if field not in case:
                                continue
                            weights=case[field]
                            targets.append(sum(w*(heads["parent"][int(i)]-heads["edited"][int(i)]) for i,w in weights.items())/sum(weights.values()))
                else:
                    i=suffix[0]
                    x,y=root[0][i]*pair[0],root[1][i]*pair[1]
                    if event_paths:
                        accepted=[path[1] for path in event_paths if len(path)==2 and path[0]==i]
                        event_p+=float(x[accepted].sum())
                        event_q+=float(y[accepted].sum())
                    # Integrate the positive and negative disjoint outcomes; there is no lattice in this replay.
                    observed[i]=float((np.abs(x-y).sum()-abs(root[0][i]-root[1][i]))/2)
            p,q=root
            common=np.minimum(p,q)
            base=float(np.abs(p-q).sum()/2)
            stops=set(req.get("stop_ids",[]))
            occupied=sorted(stops|set(observed))
            remainder=float(common.sum()-common[occupied].sum())
            exact_lower=base+sum(observed.values())
            exact_upper=exact_lower+remainder
            result=receipt["continuation"]
            if "event" in result:
                if not event_paths or {len(path) for path in event_paths}!={2} or set(observed)!={path[0] for path in event_paths}:
                    raise ValueError("independent canonical event replay requires all its two-token paths")
                errors=[]
                for name,prob in (("parent",event_p),("edited",event_q),("edited_minus_parent",event_q-event_p)):
                    limits=result[name]
                    if limits["lower"]["fraction"]!=limits["upper"]["fraction"]:
                        raise ValueError("event outcome was not fully determined")
                    errors.append(abs(limits["lower"]["value"]-prob))
                if max(errors)>tolerance:
                    raise ValueError("complete event differs from independent path products")
                results[case["name"]]=dict(full_score_hashes_matched=full_count,parent=event_p,edited=event_q,
                                           delta=event_q-event_p,max_abs_error=max(errors))
                continue
            if "tail_sampling" in result:
                t=result["tail_sampling"]
                low,high=[v["value"] for v in t["deterministic_interval"]]
                top=t["top_indices"]
                tail_mass=common.sum()-common[sorted(set(top)|stops)].sum()
                n=t["samples"]
                weighted=sum(k*observed[int(i)]/common[int(i)] for i,k in t["observed_tail_counts"].items())/n if n else 0.
                point=base+sum(observed[i] for i in top)+tail_mass*weighted
                point_error=abs(point-t["point_estimate"])
            else:
                low,high=result["lower"]["value"],result["upper"]["value"]
                point_error=None
            errors=[abs(low-exact_lower),abs(high-exact_upper)]
            if targets:
                t=receipt["target_shift"]
                errors.append(abs(targets[0]-t["nominal"]["value"]))
                if len(targets)>1:
                    errors.append(abs(targets[1]-t["comparison"]["mean"]["value"]))
                boundary=t["first_at_or_above"]
                if boundary and boundary["tv"]["value"]>0:
                    delta=heads["parent"]-heads["edited"]
                    value=targets[0]+sum(float(Fraction(m["mass"]))*(delta[m["to"]]-delta[m["from"]]) for m in boundary["moves"])
                    errors.append(abs(value-t["threshold"]["value"]))
            if point_error is not None:
                errors.append(point_error)
            if max(errors)>tolerance:
                raise ValueError(f"paired whole-vocabulary replay differs: {errors}")
            results[case["name"]]=dict(full_score_hashes_matched=full_count,independent_lower=exact_lower,
                                       independent_upper=exact_upper,target_means=targets,
                                       tail_point_error=point_error,max_abs_error=max(errors))
    finally:
        for view,original,_ in blocks:
            view.copy_(original)
        if state_sha256(model,req["fingerprint_chunk_bytes"])!=expected:
            raise ValueError("independent writes failed to restore original storage")
    save(directory/(label+"-replay.json"),{"request_sha256":checksum(request),"parent_verified":True,"cases":results})


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("directory",type=Path);ap.add_argument("label");ap.add_argument("--tolerance",required=True,type=float)
    args=ap.parse_args()
    if not np.isfinite(args.tolerance) or args.tolerance<=0:
        raise ValueError("supply a positive finite numerical tolerance")
    run(args.directory,args.label,args.tolerance)
