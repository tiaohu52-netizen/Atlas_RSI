"""Full two-token joint distributions, evaluated in batches without retaining a V by V table."""
import math

import numpy as np
import torch

from .cooperative_lineage import digest
from .cooperative_measure import isolate_torch_rng
from .state_response_bank import save_bank
from .stream_training_loss import _call, _logits
from .transfer_fit import fixed_parent
from .weight_coordinates import WeightCoordinates


def _kl_rows(log_p,log_q,p):
    # Equal log weights (including paired -inf) and zero-mass outcomes contribute exactly zero.
    active=(p>0) & (log_p!=log_q)
    ratio=torch.where(active,log_p,0.)-torch.where(active,log_q,0.)
    return (p*ratio).sum(1).cpu().numpy()


def _finite_sum(values):
    if not np.isfinite(values).all():
        return None
    try:
        return math.fsum(values)
    except OverflowError:
        return None


@torch.no_grad()
def census(loaded,req,device):
    prefix=req["prefix"]
    batch=req["first_token_batch"]
    checks=set(req["single_row_controls"])
    if type(batch) is not int or batch<1 or not prefix or any(type(i) is not int or i<0 for i in prefix):
        raise ValueError("supply a nonempty causal prefix and positive first-token batch")
    if not checks or any(type(i) is not int or i<0 for i in checks):
        raise ValueError("supply first-token indices for comparison with individual forwards")
    bound=req.get("max_paths")
    if bound is not None and (type(bound) is not int or bound<1):
        raise ValueError("the optional enumeration budget must be a positive integer")
    edit=req["edit"]
    base=edit["expected_base_digest"]
    if edit.get("expected_weight_chain",base)!=base:
        raise ValueError("census requires the declared physical parent")
    model=loaded.model
    forwards=0
    max_logits=0
    def scores(ids):
        nonlocal forwards,max_logits
        z=_logits(_call(model,{"input_ids":ids}),req.get("output_path"))
        forwards+=1
        if z.ndim!=3 or z.shape[:2]!=ids.shape or not torch.isfinite(z[:,-1]).all():
            raise ValueError("a finite token-aligned causal readout is required")
        max_logits=max(max_logits,z.numel())
        return z[:,-1].detach().to(dtype=torch.float64,copy=True)
    prefix_ids=torch.tensor([prefix],dtype=torch.long,device=device)
    controls=[]
    with fixed_parent(loaded,req["fingerprint_chunk_bytes"],base),isolate_torch_rng(model):
        with WeightCoordinates(model,edit["axes"],req["tile_elements"],req.get("journal","cpu")) as journal:
            point=edit["candidate_point"]
            zero=[0.]*len(point)
            journal.apply(point)
            if digest(journal.receipts())!=edit["expected_candidate_sha256"]:
                raise ValueError("census intervention differs from frozen stored values")
            routes=None
            if "tied_routes" in req:
                from .continuation_routes import CensusRoutes
                journal.apply(zero)
                routes=CensusRoutes(model,journal,edit,device,req["tied_routes"])
            def read(ids):
                return routes.capture(scores,ids) if routes else (scores(ids),None)
            def paired(ids):
                journal.apply(zero)
                parent,ph=read(ids)
                journal.apply(point)
                child,ch=read(ids)
                if parent.shape!=child.shape or parent.shape[1]==0:
                    raise ValueError("paired rows require the same nonempty ordered output alphabet")
                return parent,ph,child,ch
            zp,hp,zq,hq=paired(prefix_ids)
            p0,q0=zp[0].log_softmax(0),zq[0].log_softmax(0)
            if routes:
                routes.root(prefix_ids,zp,hp,zq,hq)
            size=len(p0)
            if checks and max(checks)>=size:
                raise ValueError("single row control outside the observed vocabulary")
            if bound is not None and size**2 > bound:
                raise ValueError("requested two-step census exceeds the caller's path budget")
            first_p,first_q=p0.exp(),q0.exp()
            absolute=np.empty(size)
            overlap=np.empty(size)
            forw_kl=np.empty(size)
            rev_kl=np.empty(size)
            normalization=0.
            for start in range(0,size,batch):
                end=min(start+batch,size)
                ids=torch.cat((prefix_ids.expand(end-start,-1), torch.arange(start,end,device=device)[:,None]),dim=1)
                zp,hp,zq,hq=paired(ids)
                if zp.shape!=(end-start,size) or zq.shape!=zp.shape:
                    raise ValueError("two-step enumeration requires the same output alphabet at each history")
                for i in sorted(checks.intersection(range(start,end))):
                    sp,_,sq,_=paired(ids[i-start:i-start+1])
                    c=i-start
                    controls.append({"first_token":i,"score_max_abs":max((sp[0]-zp[c]).abs().max().item(),
                                                                          (sq[0]-zq[c]).abs().max().item()),
                                     "conditional_tv_max":max((sp[0].softmax(0)-zp[c].softmax(0)).abs().sum().item(),
                                                              (sq[0].softmax(0)-zq[c].softmax(0)).abs().sum().item())/2})
                lp=zp.log_softmax(1)+p0[start:end,None]
                lq=zq.log_softmax(1)+q0[start:end,None]
                p,q=lp.exp(),lq.exp()
                normalization=max(normalization,(p.sum(1)-first_p[start:end]).abs().max().item(),
                                   (q.sum(1)-first_q[start:end]).abs().max().item())
                absolute[start:end]=(p-q).abs().sum(1).cpu().numpy()
                if routes:
                    parent_mass=first_p[start:end].cpu().numpy()
                    extra=(absolute[start:end]-abs(parent_mass-first_q[start:end].cpu().numpy()))/2
                    routes.branch(start,ids,zp,hp,zq,hq,p,extra,parent_mass)
                overlap[start:end]=torch.minimum(p,q).sum(1).cpu().numpy()
                forw_kl[start:end]=_kl_rows(lp,lq,p)
                rev_kl[start:end]=_kl_rows(lq,lp,q)
    parent=first_p.cpu().numpy();edited=first_q.cpu().numpy()
    tv=math.fsum(absolute)/2
    result={"parent_sha256":base,"candidate_sha256":edit["expected_candidate_sha256"],"prefix":prefix,
            "vocabulary":size,"ordered_two_token_paths":size**2,"first_token_batch":batch,
            "model_forward_calls":forwards,"emitted_tokens":0,"parent_restored":True,
            "peak_returned_native_logit_elements":max_logits,"single_row_controls":controls,
            "root_tv":math.fsum(abs(parent-edited))/2, "joint_tv":tv,
            "max_row_mass_closure":normalization, "l1_vs_overlap_error":abs(tv-(1-math.fsum(overlap))),
            "kl_parent_to_edited":_finite_sum(forw_kl),"kl_edited_to_parent":_finite_sum(rev_kl),
            "scope":"raw two-token continuation, including tokens after EOS; ordinary full-prefix batched forwards"}
    if result["kl_parent_to_edited"] is None or result["kl_edited_to_parent"] is None:
        result["kl_numerical_limit"]="one or more positive-mass log ratios or their sums exceed the binary64 range"
    if routes:
        result["tied_routes"]=routes.result(first_p,prefix)
    if "integrals_path" in req:
        result["first_token_integrals"]=save_bank(req["integrals_path"],root_parent=parent,root_edited=edited,
                       child_joint_l1=absolute,child_overlap=overlap,kl_parent_to_edited=forw_kl,kl_edited_to_parent=rev_kl)
    return result
