"""Distinguish response models along a frozen physical weight direction using prospective experiments."""
from bisect import bisect_left
from collections import defaultdict
from math import fsum, isfinite

import torch

from .cooperative_lineage import digest
from .cooperative_measure import frozen_parameters
from .live_distribution import measure
from .resident_research import token_scores
from .transfer_mechanism import _cases, _mix, _weighted, _weights
from .weight_coordinates import WeightCoordinates


def predictions(rows, token, h, levels, chunk):
    """Predictions of physical NLL change from probability geometry and centered finite differences."""
    reference, endpoint, plus, minus = rows
    maxima = [z.max().item() for z in rows]
    centers = [z[token].item()-m for z,m in zip(rows,maxima)]
    logz = measure(reference,token,chunk)["log_partition_minus_max"]
    def centered(tile, maximum):
        return tile.detach().to(device="cpu",dtype=torch.float64)-maximum
    means, squares, second = [], [], []
    # Work in log space for the virtual exponential interpolation at each requested amplitude.
    partitions = torch.full((len(levels),),-torch.inf,dtype=torch.float64)
    # Chunk both vocabulary and each analytic query; no [amplitudes, vocabulary] tensor is kept.
    for start in range(0,len(reference),chunk):
        a,b,positive,negative = [centered(z[start:start+chunk],m) for z,m in zip(rows,maxima)]
        logp = a-logz
        probability = logp.exp()
        velocity = (positive-negative)/(2*h)
        curvature = ((positive-a)+(negative-a))/(h*h)
        means.append(float(torch.dot(probability,velocity)))
        squares.append(float(torch.dot(probability,velocity.square())))
        second.append(float(torch.dot(probability,curvature)))
        shift = b-a
        for i,alpha in enumerate(levels):
            z=torch.logsumexp(logp+alpha*shift,dim=0)
            partitions[i]=torch.logaddexp(partitions[i],z)
    mean = fsum(means)
    target_velocity = (centers[2]-centers[3])/(2*h)
    target_curvature = ((centers[2]-centers[0])+(centers[3]-centers[0]))/(h*h)
    slope = mean-target_velocity
    fisher = max(0.,fsum(squares)-mean*mean)
    acceleration = fsum(second)-target_curvature
    base_loss = logz-centers[0]
    observed = {a:measure(z,token,chunk)["selected_nll_nats"]-base_loss for a,z in zip((1.,h,-h),rows[1:])}
    estimates={}
    for i,a in enumerate(levels):
        estimates[a] = dict(endpoint_linear=a*observed[1.],
            endpoint_exponential=float(partitions[i])-a*(centers[1]-centers[0]),
            local_linear=a*slope,local_fisher=a*slope+.5*a*a*fisher,
            local_second_order=a*slope+.5*a*a*(fisher+acceleration))
    return estimates,dict(slope=slope,fisher=fisher,network_curvature=acceleration,
                          measured_secant=(observed[h]-observed[-h])/(2*h),
                          measured_curvature=(observed[h]+observed[-h])/(h*h)),observed,base_loss


def _case_table(study):
    source_groups = {}
    rows = []
    indices = defaultdict(list)
    for label, panel in study["panels"].items():
        groups, receipts = _cases(panel)
        prior = _mix(study["source_prior"],groups)
        source_groups[label]=receipts
        for source, batch in groups.items():
            for case,w in zip(batch,_weights(batch),strict=True):
                index = len(rows)
                rows.append(case)
                partitions = [[label],[label,source]]
                if "stratum" in case:
                    partitions.append([label,"stratum",case["stratum"]])
                for key in partitions:
                    indices[tuple(key)].append((index,w*prior[source]))
    if not rows:
        raise ValueError("no cases supplied")
    return rows,indices,source_groups


def _reduce(values,indices):
    return [fsum(w*values[i] for i,w in pairs)/fsum(w for _,w in pairs) for pairs in indices.values()]


def _continuous_slopes(live, journal, axes, rows, max_elements):
    # The current weight is the actual stored endpoint. Differentiate on the chord from its stored parent.
    names = dict(live.model.named_parameters(remove_duplicate=False))
    params = list({id(names[a["parameter"]]):names[a["parameter"]] for a in axes}.values())
    if type(max_elements) is not int or max_elements < sum(p.numel() for p in params):
        raise ValueError("gradient element budget does not cover selected parameters at native granularity")
    lookup = {id(p):i for i,p in enumerate(params)}
    segments=[]
    for axis,block in zip(axes,journal.blocks,strict=True):
        d=torch.cat([part.detach().cpu().double()-original.double() for part,original in journal.tiles(block,0)])
        segments.append((lookup[id(names[axis["parameter"]])],axis.get("start",0),d))
    journal.apply([0.]*len(segments))
    result=[]
    prior={id(p):p.requires_grad for p in params}
    with frozen_parameters(live.model),torch.enable_grad():
        try:
            for p in params:
                p.requires_grad_(True)
            for row in rows:
                logits=token_scores(live,row["prefix"]).double()
                loss=torch.logsumexp(logits,dim=0)-logits[row["target"]]
                grads=torch.autograd.grad(loss,params,allow_unused=True)
                terms=[float(torch.dot(grads[i].reshape(-1)[start:start+len(delta)].detach().cpu().double(),delta))
                       for i,start,delta in segments if grads[i] is not None]
                result.append(fsum(terms))
        finally:
            for p in params:
                p.requires_grad_(prior[id(p)])
    return result


def _residual_child(predictions, measured, keep):
    """The child corrects its parent's output by interpolation between measured residuals."""
    chosen = sorted(measured)
    child = {}
    for a,base in predictions.items():
        j = bisect_left(chosen,a)
        if j==0 or j==len(chosen):
            lo=hi=chosen[min(j,len(chosen)-1)]
        else:
            lo,hi=chosen[j-1],chosen[j]
        fraction=(a-lo)/(hi-lo) if hi!=lo else 0.
        adjust=[(1-fraction)*(y-x)+fraction*(v-u) for y,x,v,u in
                zip(measured[lo],predictions[lo],measured[hi],predictions[hi],strict=True)]
        child[a]=[b+delta if i in keep else b for i,(b,delta) in enumerate(zip(base,adjust,strict=True))]
    return child


@torch.no_grad()
def run(live,req,emit=None):
    candidate=req["tested_direction"]
    h,levels=req["h"],list(dict.fromkeys(req["levels"]))
    if not isfinite(h) or not 0<h<1 or not all(isfinite(v) for v in levels):
        raise ValueError("supply finite amplitudes and a symmetric probe inside (0,1)")
    budget=req["physical_trials"]
    if type(budget) is not int or budget < 1:
        raise ValueError("the real intervention budget must be positive")
    targets=[v for v in levels if v not in (0.,h,-h,1.)]
    if not targets:
        raise ValueError("supply at least one unmeasured amplitude")
    alphas=list(dict.fromkeys([0.,h,-h,1.,*targets]))
    rows,groups,receipts=_case_table(req)
    scope=[list(k) for k in groups]
    chunk=req["vocab_chunk"]
    methods=defaultdict(lambda:defaultdict(list))
    base,observed,derivatives=[],defaultdict(list),defaultdict(list)
    with WeightCoordinates(live.model,candidate["axes"],req["tile_elements"],req.get("journal","disk")) as journal:
        def write(a):
            journal.apply([float(a)*x for x in candidate["point"]])
        def stored_point(a):
            return journal.physical_key([float(a)*x for x in candidate["point"]])
        key_to_level = {stored_point(a):a for a in (0.,1.,h,-h)}
        if len(key_to_level)!=4:
            raise ValueError("stored precision collapses calibration probes; supply distinguishable amplitudes")
        distinct = []
        collapsed = {}
        for a in targets:
            physical_key=stored_point(a)
            if physical_key in key_to_level:
                collapsed[a]=key_to_level[physical_key]
            else:
                key_to_level[physical_key]=a
                distinct.append(a)
        targets=distinct
        write(1.)
        if digest(journal.receipts())!=candidate["edits_sha256"]:
            raise ValueError("physical intervention differs from the declared endpoint")
        if "max_gradient_elements" in req:
            derivatives["autograd_slope"]=_continuous_slopes(live,journal,candidate["axes"],rows,req["max_gradient_elements"])
        for row in rows:
            sample=[]
            for a in (0.,1.,h,-h):
                write(a)
                sample.append(token_scores(live,row["prefix"]).detach().to(device="cpu",copy=True))
            pred,stats,actual,baseline=predictions(sample,row["target"],h,alphas,chunk)
            base.append(baseline)
            for a in alphas:
                for name,value in pred[a].items():
                    methods[name][a].append(value)
            for key,value in stats.items():
                derivatives[key].append(value)
            for a,value in actual.items():
                observed[a].append(value)
            del sample
        fields={k:{a:_reduce(v,groups) for a,v in curve.items()} for k,curve in methods.items()}
        stats={k:_reduce(v,groups) for k,v in derivatives.items()}
        physical={a:_reduce(v,groups) for a,v in observed.items()}
        physical[0.]=[0.]*len(groups)
        rounds=[]
        unique=set()
        parent={name:dict(curve) for name,curve in fields.items()}
        def physically_measure(a):
            write(a)
            losses=[measure(token_scores(live,r["prefix"]),r["target"],chunk)["selected_nll_nats"]-old
                    for r,old in zip(rows,base,strict=True)]
            return _reduce(losses,groups)
        for _ in range(min(budget,len(targets))):
            # The children interpolate only residuals already observed on the physical parent.
            children={k:_residual_child(v,physical,set(range(len(groups)))) for k,v in parent.items()}
            proposals={a:max(max(vals)-min(vals) for vals in zip(*(v[a] for v in children.values())))
                       for a in targets if a not in unique}
            a=max(proposals,key=proposals.get)
            forecasts={k:v[a] for k,v in children.items()}
            round_=dict(alpha=a,predictions=forecasts,prior_witnessed_amplitudes=sorted(physical),
                        disagreement=proposals[a],parent_model_predictions={k:v[a] for k,v in fields.items()})
            if emit:
                emit(dict(event="proposed_physical_amplitude",**round_))
            physical[a]=physically_measure(a)
            round_["observed"]=physical[a]
            round_["max_error"]={k:max(abs(t-v) for t,v in zip(physical[a],pred,strict=True)) for k,pred in forecasts.items()}
            if emit:
                emit(dict(event="measured_physical_amplitude",alpha=a,observed=physical[a]))
            rounds.append(round_)
            parent=children
            unique.add(a)
        boundary=None
        slope=stats.get("autograd_slope",stats["slope"])
        curvature=[f+c for f,c in zip(stats["fisher"],stats["network_curvature"],strict=True)]
        options=req.get("boundary_probe")
        if options is not None:
            factors,maximum=options["factors"],options["maximum_alpha"]
            if not factors or not isfinite(maximum) or maximum<=0 or any(not isfinite(v) or v<=0 for v in factors):
                raise ValueError("positive finite boundary test factors and maximum amplitude required")
            roots=[(-2*s/c,i) for i,(s,c) in enumerate(zip(slope,curvature,strict=True)) if s<0 and c>0]
            roots=[(a,i) for a,i in roots if a<=maximum]
            boundary=dict(positive_local_slopes=[scope[i] for i,s in enumerate(slope) if s>0],probes=[])
            if roots:
                root,i=min(roots)
                boundary.update(group=scope[i],quadratic_root=root)
                seen={stored_point(a):a for a in physical}
                for factor in factors:
                    a=factor*root
                    if a>maximum:
                        continue
                    prediction=a*slope[i]+.5*a*a*curvature[i]
                    proposal=dict(alpha=a,quadratic_change=prediction)
                    if emit:
                        emit(dict(event="proposed_zero_crossing_test",group=scope[i],**proposal))
                    identity=stored_point(a)
                    if identity in seen:
                        reference=seen[identity]
                        proposal["same_stored_point_as"]=reference
                        measured=physical[reference]
                    else:
                        measured=physically_measure(a)
                        seen[identity]=a
                    physical[a]=measured
                    boundary["probes"].append(dict(proposal,observed=measured[i]))
    return dict(committed=False,groups=scope,panels=receipts,h=h,endpoint_sha256=candidate["edits_sha256"],
                stored_collisions={str(k):v for k,v in collapsed.items()},boundary_probe=boundary,
                vjp_backwards=len(rows) if "max_gradient_elements" in req else 0,
                local=stats,amplitudes={str(a):v for a,v in physical.items()},models={
                    k:{str(a):v for a,v in curve.items()} for k,curve in fields.items()},rounds=rounds)
