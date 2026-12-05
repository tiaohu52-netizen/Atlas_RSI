"""Factor an edit of shared token rows into lookup, readout and interaction responses."""
import hashlib
import math
import random
from collections import defaultdict

import torch

from .carrier_routes import TiedRows
from .specimens.envelope import declaration, slope
from .specimens.recursive import recursive_study
from .transfer_fit import fixed_parent
from .transfer_gradients import read_panel
from .transfer_readout import documents
from .weight_coordinates import WeightCoordinates


def probabilities(scores, targets):
    z=scores.double()
    logp=z.log_softmax(-1)
    t=torch.tensor(targets).view(-1,1)
    return logp, -logp.gather(1,t).flatten()


def paired(base, changed, targets, baseline):
    logp,nll=baseline
    logq,after=probabilities(changed,targets)
    kl=(logp.exp()*(logp-logq)).sum(-1)
    delta=after-nll
    return delta,kl,kl-delta


def mean(xs):
    return math.fsum(xs)/len(xs)


def limit_error(value, tolerance, name):
    if not math.isfinite(value) or value>tolerance:
        raise ValueError(f"{name} closure error {value} exceeds {tolerance}")


def geometry(rows):
    delta=rows.delta.cpu()
    before=rows.original.cpu().double()
    singular=torch.linalg.svdvals(delta)
    energy=singular.square()
    if not energy.sum()>0:raise ValueError("the frozen edit did not displace any row")
    p=energy[energy>0]/energy.sum()
    sizes=delta.norm(dim=1)
    return dict(edited_rows=len(sizes),feature_width=delta.shape[1],row_ids=rows.ids.tolist(),
        row_displacement_norms=sizes.tolist(),matrix_displacement_norm=float(energy.sum().sqrt()),
        numerical_rank=int(torch.linalg.matrix_rank(delta)),singular_values=singular.tolist(),
        entropy_effective_rank=float((-(p*p.log()).sum()).exp()),top_energy_fraction=float(p[0]),
        relative_frobenius_displacement=float(delta.norm()/before.norm()) if before.norm()>0 else None)


def inspect_document(routes, tokens, positions, shift, tolerance, vocab_chunk, row_totals=None):
    source=tokens[:max(positions)]
    targets=[tokens[k] for k in positions]
    baseline=routes(source,positions,trace=True)
    input_only=routes(source,positions,input_scale=1,trace=True)
    output_only=routes(source,positions,output_scale=1)
    both=routes(source,positions,input_scale=1,output_scale=1)
    native=routes(source,positions,physical=True,trace=True)
    ids=routes.ids.cpu()
    d=routes.delta.cpu()
    # Close each link independently in physical coordinates.
    direct=baseline.hidden.double()@d.T
    dh=native.hidden.double()-baseline.hidden.double()
    cross=dh@d.T
    errors=dict(functional_joint=float((both.logits-native.logits).abs().max()),
                switched_hidden=float((native.hidden-input_only.hidden).abs().max()),
                readout_hidden=float((output_only.hidden-baseline.hidden).abs().max()),
                full_factorization=0.,input_response=0.,
                direct=float(((output_only.logits-baseline.logits)[:,ids]-direct).abs().max()),
                )
    weight=routes.head.weight.detach()
    projected=dh.to(weight.device)
    for start in range(0,weight.shape[0],vocab_chunk):
        stop=min(start+vocab_chunk,weight.shape[0])
        expect_in=(projected@weight[start:stop].double().T).cpu()
        physical_input=(input_only.logits[:,start:stop]-baseline.logits[:,start:stop]).double()
        errors["input_response"]=max(errors["input_response"],float((expect_in-physical_input).abs().max()))
        select=(ids>=start)&(ids<stop)
        expect_in[:,ids[select]-start]+=direct[:,select]+cross[:,select]
        delta=native.logits[:,start:stop].double()-baseline.logits[:,start:stop].double()
        errors["full_factorization"]=max(errors["full_factorization"],float((expect_in-delta).abs().max()))
    for name,error in errors.items():limit_error(error,tolerance,name)
    base=probabilities(baseline.logits,targets)
    loss_in=paired(baseline.logits,input_only.logits,targets,base)[0]
    loss_out=paired(baseline.logits,output_only.logits,targets,base)[0]
    loss,kl,gain=paired(baseline.logits,native.logits,targets,base)
    p=base[0].exp()
    mass=p[:,ids]
    # Allocate the measured log normalizer along a straight path in the unnormalized
    # vocabulary masses. Unedited rows retain their parent logits on the readout-only arm.
    native_direct=output_only.logits[:,ids].double()-baseline.logits[:,ids].double()
    moved=mass*torch.expm1(native_direct)
    total=moved.sum(-1,keepdim=True)
    if not torch.isfinite(moved).all() or torch.any(total<=-1):
        raise ArithmeticError("unnormalized-mass allocation exceeds floating range")
    alloc=moved*torch.where(total==0,1.,torch.log1p(total)/total)
    target_slots=routes.lookup[torch.tensor(targets,device=routes.device)].cpu()
    observed=torch.nonzero(target_slots>=0,as_tuple=True)[0]
    alloc[observed,target_slots[observed]]-=native_direct[observed,target_slots[observed]]
    errors["allocated_readout_nll"]=float((alloc.sum(-1)-loss_out).abs().max())
    limit_error(errors["allocated_readout_nll"],tolerance,"row NLL contributions")
    if row_totals is not None:row_totals.add_(alloc)
    center=(mass*direct).sum(-1)
    variance=(mass*direct.square()).sum(-1)-center.square()
    centered=direct-center[:,None]
    previous_h=baseline.trajectory
    changed_h=input_only.trajectory
    norm=(changed_h-previous_h).double().norm(dim=-1)
    rms=norm/math.sqrt(changed_h.shape[-1])
    edited=set(ids.tolist())
    top=baseline.logits.argmax(-1)
    rivals=baseline.logits.topk(2,dim=-1).indices
    entropies=-(p*base[0]).sum(-1)
    angle=torch.nn.functional.cosine_similarity(native.hidden.double(),baseline.hidden.double(),dim=-1)
    explicit=routes(source,positions,offset=0).logits
    errors["explicit_positions"]=float((explicit-baseline.logits).abs().max());limit_error(errors["explicit_positions"],tolerance,"explicit positions")
    shifted=routes(source,positions,offset=shift).logits
    shifted_edited=routes(source,positions,offset=shift,physical=True).logits
    retimed=paired(shifted,shifted_edited,targets,probabilities(shifted,targets))[0]
    result=[]
    for j,k in enumerate(positions):
        prefix=source[:k]
        target=targets[j]
        slot=int(target_slots[j])
        rival=int(rivals[j,0]) if int(rivals[j,0])!=target else int(rivals[j,1])
        physical_shift=native.logits[j]-baseline.logits[j]
        prior=positions.index(k-1) if k-1 in positions else None
        state_step=(baseline.hidden[j].double()-baseline.hidden[prior].double()) if prior is not None else None
        pre_norm=None if baseline.pre_norm is None else float((baseline.pre_norm[j]-input_only.pre_norm[j]).double().norm())
        result.append(dict(length=k,target=target,top_parent=int(top[j]),rival=rival,target_row_edited=target in edited,
            pre_norm_displacement=pre_norm,pre_norm_parent_size=None if pre_norm is None else float(baseline.pre_norm[j].double().norm()),
            hidden_parent_size=float(baseline.hidden[j].double().norm()),
            prefix_sha256=hashlib.sha256(torch.tensor(prefix,dtype=torch.int64).numpy().tobytes()).hexdigest(),
            input_row_exposure=sum(t in edited for t in prefix),last_row_edited=prefix[-1] in edited,
            entropy=float(entropies[j]),parent_edited_row_mass=float(mass[j].sum()),
            previous_hidden_step=float(state_step.norm()) if prior is not None else None,
            previous_readout_step=float((d@state_step).square().mean().sqrt()) if prior is not None else None,
            previous_entropy_step=float(entropies[j]-entropies[prior]) if prior is not None else None,
            projected_mean=float(center[j]),projected_std=float(variance[j].clamp_min(0).sqrt()),
            projected_target=float(direct[j,slot]) if slot>=0 else 0.,
            direct_advantage=float(centered[j,slot]) if slot>=0 else float(-center[j]),
            target_input_shift=float(dh[j]@weight[target].cpu().double()),target_cross_shift=float(cross[j,slot]) if slot>=0 else 0.,
            rival_shift=float(physical_shift[rival]),target_rival_margin_change=float(physical_shift[target]-physical_shift[rival]),
            hidden_cosine=float(angle[j]),hidden_displacement=float(dh[j].norm()),
            trace_rms=rms[:,j].tolist(),baseline_nll=float(base[1][j]),input_nll_delta=float(loss_in[j]),
            readout_nll_delta=float(loss_out[j]),interaction_nll=float(loss[j]-loss_in[j]-loss_out[j]),
            physical_nll_delta=float(loss[j]),kl=float(kl[j]),target_advantage=float(gain[j]),
            offset_nll_delta=float(retimed[j]), offset_effect=float(retimed[j]-loss[j])))
    return result,errors


def design(routes, panel, positions, focus, config):
    # The parent model's four endpoint responses imply an additive-logit child at arbitrary route gains.
    # The child ignores the lookup/readout cross term and nonlinear hidden response. Use it to propose new tests.
    ids={k:tokens[:max(positions)] for k,tokens in panel.items()}
    targets={k:[tokens[p] for p in positions] for k,tokens in panel.items()}
    saved={}
    for k,tokens in ids.items():
        base=routes(tokens,positions).logits
        inp=routes(tokens,positions,input_scale=1).logits-base
        out=routes(tokens,positions,output_scale=1).logits-base
        saved[k]=(base,inp,out,probabilities(base,targets[k])[1])
    mask=torch.tensor([k in focus for k in positions])
    def read(point,physical):
        sums=[]
        for k,(base,inp,out,base_nll) in saved.items():
            a,b=point
            scores=(routes(ids[k],positions,input_scale=a,output_scale=b).logits if physical
                    else base+a*inp+b*out)
            loss=probabilities(scores,targets[k])[1]-base_nll
            sums.append([float(loss[mask].mean()),float(loss[~mask].mean())])
        return [mean(s) for s in zip(*sums)]
    levels=list(map(float,config["levels"]))
    points=[(a,b) for a in levels for b in levels]
    withheld=[tuple(p) for p in config["audit_points"]]
    pool=[x for x in points if x not in withheld]
    predicted={x:read(x,False) for x in points}
    constant=max(slope(x,y,u,v) for i,(x,y) in enumerate(predicted.items())
                 for u,v in list(predicted.items())[i+1:])
    axes=["input_lookup_gain","output_readout_gain"]
    prior=declaration(predicted,constant,axes,[(min(levels),max(levels))]*2,{"fields":["focus","controls"]})
    raw=recursive_study(lambda x:read(x,True),pool,axes=axes,prior=prior,trials=config["trials"],
                        depth=config["depth"],virtual_trials=config["virtual_trials"],audit_points=withheld,
                        seed=config["seed"],tolerance=config["repeat_tolerance"],readout={"fields":["focus","controls"]})
    if raw["status"]!="ready":raise ValueError(f"recursive carrier study failed: {raw['status']}")
    result={k:raw[k] for k in ("status","parent_calls","virtual_calls","requested_depth","prior_status","audit")}
    result["rounds"]=[{k:v for k,v in r.items() if k in ("point","phase","prior_prediction","observed","prior_error","prediction_error")}
                      for r in raw["rounds"]]
    result["design_documents"]=list(panel)
    return result


def summarize(rows):
    groups=defaultdict(list)
    for r in rows:groups[r["length"]].append(r)
    stats={}
    fields=("baseline_nll","input_nll_delta","readout_nll_delta","interaction_nll","physical_nll_delta","kl","target_advantage",
            "parent_edited_row_mass","projected_std","direct_advantage","hidden_displacement","input_row_exposure",
            "offset_nll_delta","offset_effect","entropy","target_row_edited")
    for pos,group in groups.items():
        summary={k:mean([float(r[k]) for r in group]) for k in fields}
        for field in ("previous_hidden_step","previous_readout_step","previous_entropy_step","target_rival_margin_change",
                      "pre_norm_displacement","pre_norm_parent_size","hidden_parent_size"):
            values=[r[field] for r in group if r[field] is not None]
            summary[field]=mean(values) if values else None
        summary.update(documents=len(group),non_improving=sum(r["physical_nll_delta"]>=0 for r in group),
                       offset_sign_changes=sum((r["offset_nll_delta"]<0)!=(r["physical_nll_delta"]<0) for r in group),
                       mean_trace_rms=[mean(v) for v in zip(*(r["trace_rms"] for r in group))])
        stats[str(pos)]=summary
    return stats


@torch.no_grad()
def study(loaded,req,device):
    edit=req["edit"]
    sizes=req["panel_documents"]
    positions=req["positions"]
    focus=set(req["focus_positions"])
    if not positions or positions!=sorted(set(positions)) or any(type(i) is not int or i<1 for i in positions) or not focus or not focus<set(positions):
        raise ValueError("provide distinct ordered positive positions including focus and controls")
    shift=req["position_offset"]
    if type(req["vocab_chunk"]) is not int or req["vocab_chunk"]<1:
        raise ValueError("vocab_chunk must be a positive integer")
    if type(shift) is not int or shift<=0:raise ValueError("a positive position offset is required")
    tol=float(req["logit_tolerance"])
    if not math.isfinite(tol) or tol<0:raise ValueError("provide a finite nonnegative logit tolerance")
    rng=random.Random(req["seed"])
    panels={};receipts={}
    for label,panel in req["panels"].items():
        row,receipts[label]=read_panel(panel)
        seqs=documents(row)
        keys=sorted(k for k,t in seqs.items() if len(t)>max(positions))
        pick=rng.sample(keys,sizes[label]);panels[label]={k:seqs[k] for k in pick}
    unique=[k for p in panels.values() for k in p]
    if len(unique)!=len(set(unique)):raise ValueError("document identities must be disjoint")
    results={};errors={};counts={}
    digest_expected=edit["expected_base_digest"]
    with fixed_parent(loaded,req["fingerprint_chunk_bytes"],digest_expected):
        with WeightCoordinates(loaded.model,edit["axes"],req["tile_elements"]) as journal:
            routes=TiedRows(loaded.model,journal,edit,device,req.get("binding"))
            geom=geometry(routes)
            config=req["recursion"]
            design_panel=panels[config["panel"]]
            subset=dict(list(design_panel.items())[:config["documents"]])
            search=design(routes,subset,positions,focus,config)
            selected_rows=[]
            rank_panel=config["panel"]
            comparisons={}
            for label in [rank_panel,*[name for name in panels if name!=rank_panel]]:
                docs=panels[label]
                start=routes.calls
                rows=[]
                total=torch.zeros((len(positions),len(routes.ids)),dtype=torch.float64)
                knockout=defaultdict(list)
                for doc_index,(doc,tokens) in enumerate(docs.items()):
                    observed,closure=inspect_document(routes,tokens,positions,shift,tol,req["vocab_chunk"],total)
                    for item in observed:
                        item["document"]=doc
                        rows.append(item)
                    for k,v in closure.items():errors[k]=max(errors.get(k,0.),v)
                    if label!=rank_panel and doc_index<req.get("knockout_documents",0):
                        for rid in selected_rows:
                            held=routes(tokens[:max(positions)],positions,physical=True,omit_row=rid)
                            _,nll=probabilities(held.logits,[tokens[p] for p in positions])
                            knockout[rid].append([r["baseline_nll"]+r["physical_nll_delta"]-float(l)
                                                 for r,l in zip(observed,nll,strict=True)])
                total/=len(docs)
                if label==rank_panel:
                    ranking=total[[k in focus for k in positions]].abs().mean(0)
                    count=req.get("row_knockouts",0)
                    if type(count) is not int or not 0<=count<=len(routes.ids):
                        raise ValueError("row_knockouts must fit the edited row count")
                    selected_rows=routes.ids[ranking.argsort(descending=True,stable=True)[:count].to(routes.ids.device)].tolist()
                if knockout:
                    comparisons[label]=dict(documents=len(next(iter(knockout.values()))),
                        full_minus_omitted_nll={str(rid):[mean(x) for x in zip(*values)] for rid,values in knockout.items()})
                counts[label]=routes.calls-start
                results[label]=dict(summary=summarize(rows),rows=rows,mean_readout_nll_by_row=total.tolist())
            calls=routes.calls
            binding=routes.binding
    return dict(parent_sha256=digest_expected,candidate_sha256=edit["expected_candidate_sha256"],
                geometry=geom,binding=binding,panels=results,panel_receipts=receipts,
                recursion=search,closure_max_error=errors,forward_calls=calls,per_panel_forwards=counts,
                positions=positions,row_knockout_design=selected_rows,row_knockout_validation=comparisons,
                position_offset=shift,focus_positions=sorted(focus),parent_restored=True,emitted_tokens=0)
