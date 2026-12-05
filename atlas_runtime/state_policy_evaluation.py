"""Document-paired response and ablation measurements for a frozen state-dependent controller."""
import hashlib
import math
from pathlib import Path

import numpy as np

from .state_control import prescriptions
from .state_study_contracts import bank_reference


class Bank:
    def __init__(self,x,loss,offsets,ids,names,amplitudes):
        self.x=np.asarray(x);self.loss=np.asarray(loss);self.offsets=np.asarray(offsets)
        self.ids=list(ids);self.names=list(names);self.alphas=list(amplitudes)
        if (self.offsets.ndim!=1 or len(self.offsets)!=len(self.ids)+1 or self.offsets[0]!=0
                or self.offsets[-1]!=len(x) or not np.all(np.diff(self.offsets)>0)
                or len(set(self.ids))!=len(self.ids) or len(self.alphas)!=len(set(self.alphas))
                or 0. not in self.alphas or self.loss.shape!=(len(x),len(self.alphas))
                or self.x.shape!=(len(x),len(self.names)) or not np.isfinite(self.loss).all() or not np.isfinite(self.x).all()):
            raise ValueError("malformed document response bank")
        self.lengths=np.diff(self.offsets)
        self.document=np.repeat(np.arange(len(self.ids)),self.lengths)
        self.weights=1./self.lengths[self.document]
        self.parent=self.loss[:,self.alphas.index(0.)]
        self.changes=self.loss-self.parent[:,None]

    def subset(self,docs):
        ds=list(docs)
        keep=np.concatenate([np.arange(self.offsets[d],self.offsets[d+1]) for d in ds])
        return Bank(self.x[keep],self.loss[keep],np.r_[0,self.lengths[ds].cumsum()],
                    [self.ids[d] for d in ds],self.names,self.alphas)

    def observed(self,amplitudes):
        if len(amplitudes)!=len(self.x) or not set(np.unique(amplitudes))<=set(self.alphas):
            raise ValueError("controller requests an amplitude outside this physical experiment")
        indices=np.searchsorted(self.alphas,amplitudes) if self.alphas==sorted(self.alphas) else np.array([self.alphas.index(a) for a in amplitudes])
        return self.changes[np.arange(len(indices)),indices]

    def per_doc(self,values):
        return np.add.reduceat(values,self.offsets[:-1])/self.lengths


def read_bank(ref):
    from .state_response_bank import checksum
    ref=bank_reference(ref)
    if checksum(ref["path"])!=ref["sha256"].removeprefix("sha256:"):
        raise ValueError("state bank differs from its registered digest")
    with np.load(ref["path"],allow_pickle=False) as f:
        return Bank(f["features"],f["losses"],f["offsets"],f["document_ids"].tolist(),f["feature_names"].tolist(),f["amplitudes"].tolist())


def score(bank,levels,risk,folds):
    values=bank.observed(levels);means=bank.per_doc(values)
    if len(means)<max(2,folds):raise ValueError("more independent documents are needed")
    se=float(means.std(ddof=1)/math.sqrt(len(means)))
    return dict(mean=float(means.mean()),se=se,upper=float(means.mean()+risk*se),
                fold_means=[float(means[k::folds].mean()) for k in range(folds)],
                amplitude_counts={str(a):int(np.count_nonzero(levels==a)) for a in bank.alphas})


def audit(req):
    ref=bank_reference(req["bank"])
    return audit_bank(read_bank(ref),dict(req,bank=ref))


def audit_bank(bank,req):
    package=req["policy"];policy=package.get("policy",package)
    if bank.alphas!=policy["amplitudes"]:
        raise ValueError("model intervention amplitudes differ from the frozen controller")
    specs={"state":policy,**package.get("ablations",{})}
    outputs={};undefined=np.zeros(len(bank.x),dtype=bool);reason=None
    for name,spec in specs.items():
        result=prescriptions(spec,bank.names,bank.x)
        undefined|=result["undefined"]
        outputs[name]=result["amplitude"]
        if reason is None:reason=result["undetermined"]["reason"]
    if undefined.any():
        # The audit compares policies on one sample. A row where a policy has no dose carries no
        # comparable reading, so the audit publishes nothing instead of a different sample.
        raise ValueError("undetermined direction reading: %d of %d bank rows carry the named undetermined "
                         "direction state, so a policy has no dose there; the audit compares policies on "
                         "one sample and publishes no report (%s)"
                         % (int(np.count_nonzero(undefined)),len(bank.x),reason))
    for alpha in bank.alphas:outputs["fixed/"+str(alpha)]=np.full(len(bank.x),alpha)
    pos=np.concatenate([np.arange(1,n+1) for n in bank.lengths])
    if "position_control" in req:
        outputs["length_baseline"]=np.isin(pos,req["position_control"]).astype(float)
    boot=req["bootstrap"];draws=boot["draws"];level=boot["level"]
    if type(draws) is not int or draws<2 or not 0<level<1:raise ValueError("invalid document resampling options")
    reports={}
    def measured(values):
        per=bank.per_doc(values)
        rng=np.random.default_rng(boot["seed"]);rep=[]
        for i in range(0,draws,128):
            rep.extend(per[rng.integers(len(per),size=(min(128,draws-i),len(per)))].mean(1).tolist())
        interval=np.quantile(rep,[(1-level)/2,(1+level)/2]).tolist()
        return dict(mean=float(per.mean()),interval=interval,token_weighted=float(values.mean()),
                    improved_documents=int(np.count_nonzero(per<0.)),worse_documents=int(np.count_nonzero(per>0.)),
                    chosen_delta_by_doc=dict(zip(bank.ids,per.tolist())))
    for k,levels in outputs.items():
        d=bank.observed(levels)
        previous=np.r_[0.,levels[:-1]];previous[bank.offsets[:-1]]=0.
        transitions={}
        for a in bank.alphas:
            for b in bank.alphas:
                if a==b:continue
                count=int(np.count_nonzero((previous==a)&(levels==b)))
                if count:transitions[str(a)+"->"+str(b)]=count
        reports[k]=dict(**measured(d), amplitude_counts={str(a):int(np.count_nonzero(levels==a)) for a in bank.alphas},
                        transitions=transitions)
    # Exact expected loss when chosen doses are randomly exchanged across documents at the
    # same prefix length. This keeps the realized length-dependent dose histogram intact.
    levels=outputs["state"]; permuted=np.zeros(len(levels))
    counts=np.bincount(pos)
    for j,a in enumerate(bank.alphas):
        hist=np.bincount(pos,weights=(levels==a),minlength=len(counts))
        permuted+=bank.changes[:,j]*hist[pos]/counts[pos]
    controls=dict(position_matched_permutation_expectation=measured(permuted),
                  state_minus_permutation=measured(bank.observed(levels)-permuted))
    return dict(documents=len(bank.ids),targets=len(bank.x),results=reports,bank=req.get("bank"),bootstrap=boot,
                conditional_controls=controls)
