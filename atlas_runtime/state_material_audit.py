"""Within-model, within-material assessment of state-enter, dose and withdrawal decisions."""
import math
import json
from pathlib import Path

import numpy as np

from .state_control import actions
from .state_policy_evaluation import audit_bank,read_bank


def _recorded_profile(ref, bank):
    """An older NPZ can be bound to the exact native attempt which created its data."""
    from .state_response_bank import checksum
    task=Path(ref["task_file"])
    if checksum(task)!=ref["task_sha256"]:
        raise ValueError("different native task metadata")
    record=json.loads(task.read_bytes())
    step=next(s for s in record["steps"] if s["id"]==ref["step"])
    attempt=next(a for a in step["attempts"] if a["number"]==ref["attempt"])
    raw=Path(attempt["artifact"])
    if attempt["status"]!="ready" or checksum(raw)!=ref["artifact_sha256"]:
        raise ValueError("unverified native bank attempt")
    req=attempt["request"]["request"]
    with raw.open(encoding="utf8") as stream:
        output=None
        for line in stream:
            row=json.loads(line)
            if "done" in row:
                output=row["done"]["output"]["value"]
    if (req["op"]!="state_response_bank" or not output or output["bank"]["sha256"]!=bank["sha256"]
            or output["prefix_shape"]!=req["prefix_shape"] or Path(req["bank_path"]).resolve()!=Path(bank["path"]).resolve()):
        raise ValueError("native receipt does not attest to this response bank")
    return {key:req[key] for key in ("prefix_shape","sequence_block","vocab_block","padding_id")}


def stratified(values, weights, bootstrap):
    """Paired document differences. Sample each material independently and retain its declared mass."""
    if set(values)!=set(weights) or not math.isclose(math.fsum(weights.values()),1.,abs_tol=1e-12,rel_tol=0):
        raise ValueError("material weights must name every stratum and sum to one")
    draws,confidence=bootstrap["draws"],bootstrap["level"]
    if type(draws) is not int or draws<2 or not 0<confidence<1:
        raise ValueError("supply a resampling budget and a probability in (0,1)")
    rng=np.random.default_rng(bootstrap["seed"])
    resampled=np.zeros(draws)
    mean=0.
    for k in sorted(values):
        row=np.asarray(values[k],dtype=np.float64)
        if row.ndim!=1 or len(row)<2 or not np.isfinite(row).all() or not math.isfinite(weights[k]) or weights[k]<0:
            raise ValueError("each stratum needs finite document changes and nonnegative weight")
        mean+=float(row.mean())*weights[k]
        for i in range(0,draws,256):
            n=min(draws-i,256)
            resampled[i:i+n]+=row[rng.integers(len(row),size=(n,len(row)))].mean(1)*weights[k]
    lower,upper=np.quantile(resampled,[(1-confidence)/2,(1+confidence)/2])
    return dict(mean=mean,interval=[float(lower),float(upper)])


def evaluate(req):
    from .state_study_contracts import bank_reference, feature_mapping

    req=dict(req,bank=bank_reference(req["bank"]))
    bank=read_bank(req["bank"])
    transfer=feature_mapping(req.get("feature_map"))
    # Bind the measured response coordinates as well as the byte identity of the response bank itself.
    with np.load(req["bank"]["path"],allow_pickle=False) as f:
        for name in ("parent_sha256","edit_sha256","panel_sha256"):
            if f[name].item()!=req[name]:
                raise ValueError("different frozen model, intervention or documents: "+name)
        if transfer is not None:
            if transfer["target_parent"]!=req["parent_sha256"] or transfer["target_edit"]!=req["edit_sha256"]:
                raise ValueError("feature map belongs to a different target intervention")
            profile=transfer.get("target_observation_profile")
            if not isinstance(profile,dict):
                raise ValueError("threshold calibration must declare its observation profile")
            missing=any(k not in f for k in ("prefix_shape","sequence_block","vocab_block","padding_id"))
            extra=_recorded_profile(req["bank_execution"],req["bank"]) if missing and "bank_execution" in req else {}
            for key in ("prefix_shape","sequence_block","vocab_block","padding_id"):
                measured=f[key].item() if key in f else extra.get(key)
                if measured!=profile[key]:
                    raise ValueError("feature calibration and measured bank differ in "+key)
    material=req["materials"]
    flat=[x for docs in material.values() for x in docs]
    if len(set(flat))!=len(flat) or set(flat)!=set(bank.ids):
        raise ValueError("each measured document belongs to exactly one registered material")
    lookup={doc:i for i,doc in enumerate(bank.ids)}
    spec=req["policy"].get("policy",req["policy"])
    by_material={}
    vectors={}
    def register(name,key,values):
        vectors.setdefault(name,{})[key]=values
    for key,ids in material.items():
        subset=bank.subset([lookup[d] for d in ids])
        if transfer is not None:
            from . import state_feature_transport
            subset.x=state_feature_transport.transform(transfer,subset.names,subset.x)
        r=audit_bank(subset,req)
        arm=r["results"]["state"]
        for name,v in r["results"].items():
            register(name,key,[v["chosen_delta_by_doc"].pop(d) for d in ids])
            del v["chosen_delta_by_doc"]
        for name,v in r["conditional_controls"].items():
            register(name,key,[v["chosen_delta_by_doc"].pop(d) for d in ids])
            del v["chosen_delta_by_doc"]
        levels=actions(spec,subset.names,subset.x)
        selected=subset.observed(levels)
        previous=np.r_[0.,levels[:-1]]
        previous[subset.offsets[:-1]]=0.
        withdraw=(previous!=0)&(levels==0)
        delayed=levels.copy()
        delayed[withdraw]=previous[withdraw]
        full_on=np.where(levels==0,0.,max(subset.alphas))
        different=full_on!=levels
        positions=np.concatenate([np.arange(1,n+1) for n in subset.lengths])
        mixed_lengths=[int(pos) for pos in np.unique(positions) if np.unique(levels[positions==pos]).size>1]
        checks={}
        for title,control,mask in [("state_minus_delay_one_withdrawal",delayed,withdraw),
                                   ("state_minus_full_on_same_boundaries",full_on,different)]:
            difference=selected-subset.observed(control)
            per=subset.per_doc(difference)
            register(title,key,per)
            checks[title]=dict(affected=int(mask.sum()),affected_mean=float(difference[mask].mean()) if mask.any() else None,
                               document_mean=float(per.mean()))
        by_material[key]=dict(documents=len(ids),targets=len(levels),actions=arm["amplitude_counts"],
            withdrawals=int(withdraw.sum()),heterogeneous_prefix_lengths=len(mixed_lengths),
            share_of_targets_at_heterogeneous_lengths=float(np.isin(positions,mixed_lengths).mean()),
            mean_summary={k:{n:v[n] for n in ("mean","interval","token_weighted","improved_documents","worse_documents")}
                          for k,v in r["results"].items()},
            matched_position_comparisons=r["conditional_controls"],switch_controls=checks,transitions=arm["transitions"])
        if "sequential" in req:
            from .cooperative_lineage import digest
            from .state_policy_sequential import audit_sequential
            frozen=req["sequential"]
            if frozen["state_policy_digest"]!=digest(spec):
                raise ValueError("online evidence rule belongs to a different source policy")
            seq=audit_sequential(subset,spec,frozen,req["bootstrap"])
            for title,v in seq["results"].items():
                register("online/"+title,key,[v["chosen_delta_by_doc"].pop(d) for d in ids])
                del v["chosen_delta_by_doc"]
            by_material[key]["online"]={n:seq[n] for n in ("results","amplitude_counts","counts","transitions","max_bound_violation")}
    pooled={k:stratified(v,req["material_weights"],req["bootstrap"]) for k,v in vectors.items()}
    # Distinguish the effect of independently fitted ablations from the effect of shuffled input states.
    for k,v in vectors.items():
        if k in ("state","fixed/0.0") or k.startswith(("state_minus","online/")) or k=="position_matched_permutation_expectation":
            continue
        pooled["state_minus/"+k]=stratified({g:np.asarray(vectors["state"][g])-v[g] for g in material},
                                              req["material_weights"],req["bootstrap"])
    return dict(materials=by_material,material_equal=pooled,
                primary_pass=pooled["state"]["interval"][1]<0,
                parent_sha256=req["parent_sha256"],edit_sha256=req["edit_sha256"],
                panel_sha256=req["panel_sha256"],bank_sha256=req["bank"]["sha256"],
                bootstrap=req["bootstrap"],material_weights=req["material_weights"])
