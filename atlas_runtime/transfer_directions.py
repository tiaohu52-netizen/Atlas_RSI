"""Construct and falsify local directions under document-conditional gradient disagreement."""
from collections import defaultdict
import math

import numpy as np

from .cooperative_lineage import digest
from .specimens.envelope import declaration,slope
from .specimens.recursive import recursive_study
from .transfer_fit import fixed_parent
from .transfer_gradients import PanelReader, document_mean, finite_probe, read_panel
from .weight_coordinates import WeightCoordinates


def common_descent(gradients,iterations):
    """Frank-Wolfe on ||sum p_i g_i||²/2 over the simplex, with exact segment minimization."""
    g = np.asarray(gradients,dtype=np.float64)
    if g.ndim!=2 or not len(g) or not np.isfinite(g).all() or type(iterations) is not int or iterations<1:
        raise ValueError("finite group gradients and a positive iteration budget are required")
    w = np.full(len(g),1/len(g))
    for _ in range(iterations):
        avg = w@g
        j = int(np.argmin(g@avg))
        step = g[j]-avg
        norm = step@step
        if norm==0: break
        alpha = min(1.,max(0.,float(-(avg@step)/norm)))
        if alpha==0: break
        w *= 1-alpha
        w[j] += alpha
    avg=w@g
    return -avg,w,float(max(0.,avg@avg-np.min(g@avg)))


def residual(v,normal):
    sq = normal@normal
    return v-normal*(v@normal/sq) if sq>0 else v.copy()


def coordinate_axes(space,vector):
    """Only touched contiguous ranges are exported; the same public axis handles fit and replay."""
    axes=[]
    for (name,i),v in zip(space,vector,strict=True):
        if not v: continue
        if axes and axes[-1]["parameter"]==name and axes[-1]["stop"]==i:
            axes[-1]["direction"].append(float(v)); axes[-1]["stop"]+=1
        else:
            axes.append(dict(parameter=name,start=i,stop=i+1,direction=[float(v)]))
    return axes


def mechanisms(fit,handoff,domain,iterations):
    space = fit["space"]
    legacy=np.asarray(fit["legacy_delta"])
    local=np.asarray([any(b["parameter"]==name and b["start"]<=i<b["stop"] for b in handoff["blocks"]) for name,i in space])
    if not local.any(): raise ValueError("measured physical blocks are absent from the gradient surface")
    allow = local if domain=="local" else np.ones(len(space),dtype=bool)
    gradients = {k:np.asarray(v,dtype=np.float64)*allow for k,v in fit["gradients"].items()}
    conditions = sorted(k for k in gradients if k.startswith("legacy/"))
    positions = sorted(k for k in gradients if k.startswith("position/"))
    if len(conditions)!=2:
        raise ValueError("the development panel must observe both signs of the prior intervention")
    cases = conditions+positions
    common, weights, gap = common_descent([gradients[k] for k in cases],iterations)
    difference=gradients[conditions[0]]-gradients[conditions[1]]
    # Estimate the differential response measured upstream under actual block ablations.
    design, contrast = [],[]
    for arm in handoff["masks"]:
        stats=arm["by_stratum"]
        design.append(arm["point"])
        contrast.append(stats["harmed"]-stats["preserved_or_improved"])
    matrix=np.asarray(design,dtype=float)
    if matrix.ndim!=2 or matrix.shape[1]!=len(handoff["blocks"]) or not np.isfinite(contrast).all():
        raise ValueError("matched conditional readouts for each ablation are required")
    coeff,_,rank,_=np.linalg.lstsq(matrix,np.asarray(contrast),rcond=None)
    normal=np.zeros(len(space))
    for j,b in enumerate(handoff["blocks"]):
        touched=np.asarray([name==b["parameter"] and b["start"]<=i<b["stop"] for name,i in space])
        if touched.any():
            parent_level=next((t for a,t in zip(handoff["axes"],handoff["point"],strict=True)
                               if a["parameter"]==b["parameter"] and a["start"]<=b["start"]<b["stop"]<=a["stop"]),None)
            if parent_level is None or parent_level==0:raise ValueError("a probe block has no nonzero frozen parent axis")
            v=legacy[touched]/parent_level
            if v@v:normal[touched]=coeff[j]*v/(v@v)
    primary=gradients["all"]
    raw={"terminal_gradient":-primary,"common_descent":common,
         "conditional_residual":-residual(primary,difference),"ablation_residual":-residual(primary,normal)}
    if "dense" in gradients:
        d=gradients["dense"]
        raw.update(dense_gradient=-d, dense_conditional_residual=-residual(d,difference),
                   dense_ablation_residual=-residual(d,normal))
    basis,labels=[],[]
    length=float(np.linalg.norm(legacy))
    if not length:raise ValueError("the original direction has no stored effect")
    for name,v in raw.items():
        size=float(np.linalg.norm(v))
        if size:
            unit=v*(length/size)
            if not any(np.allclose(unit,u,atol=1e-14,rtol=1e-13) for u in basis):
                basis.append(unit);labels.append(name)
    if not basis:raise ValueError("all available derivatives vanished in the stored parameter region")
    mechanism=dict(conditional_gradients=conditions,gradient_groups=cases,common_weights=dict(zip(cases,weights.tolist())),
                   common_duality_gap=gap,ablation_matrix_rank=int(rank),
                   ablation_contrast_coefficients=coeff.tolist(),ablation_normal_norm=float(np.linalg.norm(normal)),
                   old_step_norm=length,labels=labels)
    return np.asarray(basis),labels,mechanism


def summary(rows,base,values,old):
    changes=[b-a for a,b in zip(base,values,strict=True)]
    buckets=defaultdict(list)
    for i,row in enumerate(rows):
        buckets["all"].append(i)
        buckets["position/"+row["group"]].append(i)
        buckets["legacy/harmed" if old[i]>base[i] else "legacy/preserved_or_improved"].append(i)
    return {k:document_mean([rows[i] for i in ix],[changes[i] for i in ix]) for k,ix in buckets.items()}


def physical(reader,model,rows,space,vector,tile,base):
    axes=coordinate_axes(space,vector)
    if not axes:return reader.losses(rows)
    with WeightCoordinates(model,axes,tile) as journal:
        journal.apply([1.]*len(axes))
        return reader.losses(rows)


def explore(model,reader,fit,rows,handoff,req,scope):
    import hashlib
    import torch
    basis,labels,explanation=mechanisms(fit,handoff,scope,req["solver_iterations"])
    gradients=fit["gradients"]
    stats=sorted(k for k in gradients if k!="dense")
    slopes=np.array([gradients[k] for k in stats])@basis.T
    n=len(basis)
    scales=req["scales"]
    if not scales or any(not math.isfinite(t) or t<=0 for t in scales):
        raise ValueError("positive finite candidate amplitudes required")
    grid=[tuple(0. for _ in range(n))]
    family={}
    for j,key in enumerate(labels):
        for t in scales:
            x=tuple(float(t) if i==j else 0. for i in range(n))
            grid.append(x);family[x]=(key,float(t))
    bounds=[(0.,max(scales))]*n
    # A first-order child of the actual measured gradients. The enclosing specimen may disagree.
    prior_samples={x:tuple(slopes@x) for x in grid}
    bound=max(slope(x,prior_samples[x],z,prior_samples[z]) for i,x in enumerate(grid) for z in grid[:i])
    prior=declaration(prior_samples,max(bound,float(np.abs(slopes).sum(axis=1).max())),labels,bounds,{"fields":stats})
    grouped=defaultdict(list)
    for j,(name,i) in enumerate(fit["space"]):
        grouped[name].append((j,i))
    params=dict(model.named_parameters(remove_duplicate=False))
    original=[]
    for name,pairs in grouped.items():
        columns,ix=zip(*pairs)
        original.append((list(columns),params[name].detach().reshape(-1)[list(ix)].cpu()))
    def stored_state(x):
        direction=np.asarray(x)@basis
        h=hashlib.sha256()
        for columns,previous in original:
            delta=torch.from_numpy(direction[columns])
            changed=torch.where(delta!=0,(previous.double()+delta).to(previous.dtype),previous)
            h.update(changed.contiguous().view(torch.uint8).numpy())
        return h.hexdigest()
    measured={}
    def observe(x):
        vec=np.asarray(x)@basis
        values=physical(reader,model,rows,fit["space"],vec,req["tile_elements"],fit["base_nll"])
        metrics=summary(rows,fit["base_nll"],values,fit["old_nll"])
        measured[tuple(x)]=metrics
        return [metrics[k] for k in stats]
    report=recursive_study(observe,grid,prior=prior,axes=labels,readout={"fields":stats},
                           input_key=stored_state,**req["recursion"])
    if report["status"]!="ready": raise RuntimeError("recursive direction experiments failed: "+report["status"])
    # All selection candidates must already have been measured on fit. Keep counterfactual
    # controls even if the sparse fit panel disfavors them compared to the mechanism correction.
    by_family=defaultdict(list)
    fit_records=[]
    for x,m in measured.items():
        if x not in family:continue
        name,t=family[x]
        row=dict(family=name,scale=t,point=list(x),fit=m,
                 predicted=dict(zip(stats,(slopes@x).tolist())))
        fit_records.append(row)
        by_family[name].append(row)
    if type(req["shortlist"]) is not int or req["shortlist"]<1:
        raise ValueError("shortlist must be a positive integer")
    shortlist=sorted((min(arms,key=lambda a:a["fit"]["all"]) for arms in by_family.values()),
                     key=lambda a:a["fit"]["all"])[:req["shortlist"]]
    ordered=sorted(fit_records,key=lambda r:r["fit"]["all"])
    for row in ordered:
        if len(shortlist)>=req["shortlist"]:break
        if row not in shortlist:shortlist.append(row)
    waves=[dict(phase=r["phase"],point=r["point"],observed=r.get("observed"),prior_error=r.get("prior_error"),
                virtual_levels=[node["level"] for node in r["virtual_nodes"]]) for r in report["rounds"]]
    return basis,shortlist,dict(domain=scope,explanation=explanation,fit_experiments=fit_records,
                                recursion={k:report[k] for k in ("parent_calls","virtual_calls","root_repeat_error","prior_status","requested_depth","input_count")},
                                rounds=waves,specimen=report["specimen"],virtual_examples=next(
                                (r["virtual_nodes"] for r in report["rounds"] if r["virtual_nodes"]),[]))


def solve(loaded,req,device):
    fit=req["fit_readings"]; handoff=req["handoff"]; source=req["legacy"]
    if (handoff["parent_sha256"]!=fit["parent_sha256"] or fit["parent_sha256"]!=source["base_model_digest"] or
        fit["legacy_receipts_sha256"]!=source["candidate_edits_sha256"] or
        handoff["original_edits_sha256"]!=source["candidate_edits_sha256"] or handoff["axes"]!=source["axes"] or
        handoff["point"]!=source["candidate"]):
        raise ValueError("gradient and mechanism evidence refer to different parents or interventions")
    rows,receipt=read_panel(req["fit"]);sel,sel_receipt=read_panel(req["selection"])
    if receipt!=fit["fit_receipt"] or {r["document"] for r in rows}.intersection(r["document"] for r in sel):
        raise ValueError("gradient fit changed or selection documents overlap")
    reader=PanelReader(loaded.model,device,req["microbatch"])
    with fixed_parent(loaded,req["fingerprint_chunk_bytes"],fit["parent_sha256"]) as parent:
        baseline=reader.losses(sel)
        old,_=finite_probe(reader,loaded.model,sel,source["axes"],source["candidate"],req["tile_elements"],source["candidate_edits_sha256"])
        stages=[];proposals=[]
        for domain in req["domains"]:
            if domain not in ("local","parent_parameters"):raise ValueError("invalid candidate domain")
            basis,shortlist,stage=explore(loaded.model,reader,fit,rows,handoff,req,domain)
            stage["selection"]=[]
            for row in shortlist:
                vector=np.asarray(row["point"])@basis
                values=physical(reader,loaded.model,sel,fit["space"],vector,req["tile_elements"],baseline)
                s=summary(sel,baseline,values,old)
                positive=[k for k,v in s.items() if v>=0]
                entry=dict(family=row["family"],scale=row["scale"],domain=domain,fit=row["fit"],
                           selection=s,non_improving=positive)
                stage["selection"].append(entry)
                proposals.append((entry,vector))
            stages.append(stage)
            if any(not e["non_improving"] for e,_ in proposals):break
        eligible=[(e,v) for e,v in proposals if not e["non_improving"]]
        choice,vector=min(eligible or proposals,key=lambda pair:pair[0]["selection"]["all"])
        axes=coordinate_axes(fit["space"],vector);point=[1.]*len(axes)
        with WeightCoordinates(loaded.model,axes,req["tile_elements"]) as journal:
            journal.apply(point);edits=journal.receipts()
    return dict(parent_sha256=parent,expected_base_digest=parent,expected_weight_chain=parent,
                axes=axes,candidate_point=point,expected_candidate_sha256=digest(edits),edits=edits,
                fit_receipt=receipt,selection_receipt=sel_receipt,handoff_sha256=digest(handoff),
                fit_readings_sha256=digest(fit),legacy_selection=summary(sel,baseline,old,old),
                passes_all_selection_groups=bool(eligible),selected=choice,stages=stages,forward_calls=reader.calls,
                scope="single frozen candidate on selection; independent evidence required for transfer")
