"""Estimate repeated-context log odds and realize them as low-rank corrections of observed token rows."""
from collections import defaultdict
import math

import torch


@torch.no_grad()
def prefix_corrections(rows,bank,readout,settings):
    by_prefix=defaultdict(dict)
    for i,row in enumerate(rows):
        p=tuple(row["prefix"]);doc=row["document"]
        if doc in by_prefix[p] and rows[by_prefix[p][doc]]["target"]!=row["target"]:
            raise ValueError("one document contains contradictory targets for the same prefix")
        by_prefix[p][doc]=i
    minimum=settings["minimum_documents"]
    pseudo=settings["prior_strength"];ridge=settings["covariance_ridge"];fit_ridge=settings["fit_ridge"]
    if type(minimum) is not int or minimum<2 or not all(math.isfinite(x) and x>0 for x in (pseudo,ridge,fit_ridge)):
        raise ValueError("specify positive shrinkage and repeated-document support")
    device=readout.W.device
    keys=sorted((p for p in by_prefix if len(by_prefix[p])>=minimum),key=lambda p:(-len(by_prefix[p]),p))
    if not keys:return {},[]
    all_h=bank.to(device=device,dtype=torch.float64)
    centers=[];targets=[];records=[];mass=[]
    for p in keys:
        ix=list(by_prefix[p].values());ys=[rows[i]["target"] for i in ix]
        h=all_h[ix].mean(0,keepdim=True)
        z=torch.nn.functional.linear(h.float(),readout.W,readout.b).double()
        logp=z.log_softmax(-1)[0];prior=logp.exp()
        y=torch.tensor(ys,device=device)
        counts=(y[:,None]==readout.ids[None]).sum(0).double()
        outside_count=len(ix)-int(counts.sum())
        outside_prior=(1-prior[readout.ids].sum()).clamp_min(torch.finfo(torch.float64).tiny)
        outside_ratio=(outside_count+pseudo*outside_prior)/outside_prior
        sub_prior=prior[readout.ids].clamp_min(torch.finfo(torch.float64).tiny)
        # Unchanged vocabulary rows retain the collective complementary probability.
        desired=(counts/sub_prior+pseudo).log()-outside_ratio.log()
        centers.append(h[0]);targets.append(desired);mass.append(len(ix))
        records.append(dict(prefix=list(p),documents=len(ix),target_types=len(set(ys)),
                 edited_target_count=int(counts.sum()),outside_count=outside_count,
                 hidden_max_deviation=(all_h[ix]-h).abs().max().item(),
                 max_abs_desired_relative_logit=desired.abs().max().item()))
    H=torch.stack(centers);D=torch.stack(targets)
    cov=all_h.T@all_h/len(all_h)
    eye=torch.eye(cov.shape[0],device=device,dtype=cov.dtype)
    cov=cov+ridge*cov.diag().mean()*eye
    invH=torch.linalg.solve(cov,H.T)
    gram=H@invH
    reg=fit_ridge*gram.diag().mean()*torch.eye(len(H),device=device,dtype=cov.dtype)
    v=torch.linalg.solve(gram+reg,invH.T)
    conditional=D.T@v
    # Ablation keeps the same desired odds averaged across contexts.
    w=torch.tensor(mass,device=device,dtype=cov.dtype);w/=w.sum()
    constant=torch.linalg.solve(cov,all_h.mean(0))
    common=(w@D)[:,None]*constant
    return {"prefix_conditional":dict(tokens=conditional.float().cpu()),"prefix_marginal":dict(tokens=common.float().cpu())},records
