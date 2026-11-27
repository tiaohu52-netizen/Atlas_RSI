"""Probability and information cost of group-wise changes to a measured readout."""
from hashlib import sha256
import json
import math

import numpy as np
from scipy.special import logsumexp, xlogy


from atlas_runtime.contract.generated import schema_id


_ODDS_SCHEMA = schema_id("partition_odds")
_LAW_SCHEMA = schema_id("partition_law")
_SHIFT_SCHEMA = schema_id("partition_shift")
_RESPONSE_SCHEMA = schema_id("partition_response")


def identity(value):
    data=json.dumps(value,sort_keys=True,allow_nan=False,ensure_ascii=False,separators=(",",":"))
    return sha256(data.encode()).hexdigest()


def law(odds):
    labels=odds["labels"]
    if (odds["schema"]!=_ODDS_SCHEMA or not labels or len(set(labels))!=len(labels)
            or any(not isinstance(n,str) or not n for n in labels)):
        raise ValueError("invalid partition odds")
    x=np.asarray(odds["log_odds"],dtype=np.float64)
    shape=odds["row_shape"]
    if (any(type(n) is not int or n<1 for n in shape) or x.shape!=(math.prod(shape),len(labels)-1)
            or not np.isfinite(x).all()):
        raise ValueError("contrast rows do not match the measured positions and groups")
    z=np.column_stack((x,np.zeros(len(x))))
    extended={}
    for key,low in odds.get("low_words",{}).items():
        i=int(key)
        if (str(i)!=key or i<0 or i>=len(x) or len(low)!=len(labels)-1 or
                not all(math.isfinite(v) for v in low)):
            raise ValueError("invalid low words in contrast coordinates")
        extended[key]=[z[i].tolist(),[*low,0.]]
    z-=z.max(axis=1,keepdims=True)
    for key,(hi,low) in extended.items():
        z[int(key)]=_differences(hi,low,np.arange(len(hi)),np.zeros(len(hi)))
    logp=z-logsumexp(z,axis=1,keepdims=True)
    if not np.isfinite(logp).all():
        raise ValueError("normalized log-masses exceed the numerical range")
    return dict(schema=_LAW_SCHEMA,subject=identity(odds),labels=labels,row_shape=shape,
                partition_sha256=odds["partition_sha256"],log_probabilities=logp.tolist(),
                **({"contrast_expansions":extended} if extended else {}))


def _read(law):
    x=np.asarray(law["log_probabilities"],dtype=np.float64)
    labels=law["labels"]
    if (law["schema"]!=_LAW_SCHEMA or x.shape!=(math.prod(law["row_shape"]),len(labels))
            or not len(x) or not len(labels) or len(set(labels))!=len(labels)
            or not np.isfinite(x).all() or np.max(abs(logsumexp(x,axis=1)))>1e-10):
        raise ValueError("expected normalized log masses on the measured partition")
    for key,(hi,low) in law.get("contrast_expansions",{}).items():
        i=int(key)
        if (str(i)!=key or not 0<=i<len(x) or len(hi)!=len(labels) or len(low)!=len(labels)
                or not all(math.isfinite(v) for v in (*hi,*low))):
            raise ValueError("invalid expanded contrast row")
        centered=np.asarray(_differences(hi,low,np.arange(len(hi)),np.zeros(len(hi))))
        if not np.allclose(centered-logsumexp(centered),x[i],rtol=np.finfo(float).eps*4,atol=1e-12):
            raise ValueError("contrast expansion disagrees with the normalized probabilities")
    return x,labels


def _differences(hi,low,columns,shift):
    anchor=max(range(len(columns)),key=lambda j:math.fsum((hi[columns[j]],low[columns[j]],shift[j])))
    ref=columns[anchor]
    return [math.fsum((hi[c],-hi[ref],low[c],-low[ref],s,-shift[anchor])) for c,s in zip(columns,shift)]


def _tilt(logp,columns,shift,extended):
    original_shift=shift
    offset=float(shift.max())
    shift=shift-offset
    raw=logp[:,columns]+shift
    maximum=raw.max(axis=1,keepdims=True)
    centered=raw-maximum
    for key,(hi,low) in extended.items():
        i=int(key)
        centered[i]=_differences(hi,low,columns,original_shift)
        # _differences chooses its anchor from contrast coordinates. Recompute the
        # baseline for that coordinate if normalized parent logs lost low bits.
        anchor=max(range(len(columns)),key=lambda j:math.fsum((hi[columns[j]],low[columns[j]],original_shift[j])))
        maximum[i,0]=math.fsum((logp[i,columns[anchor]],shift[anchor]))
    correction=logsumexp(centered,axis=1,keepdims=True)
    logq=centered-correction
    if not np.isfinite(logq).all():
        raise ValueError("requested logit shift exceeds the numerical range")
    return logq,(maximum+correction)[:,0]+offset


def solve(law,goal):
    """I-projection with fixed context marginal and prescribed mean group probabilities."""
    logp,labels=_read(law)
    target=goal["probabilities"]
    if set(target)!=set(labels):
        raise ValueError("specify an average target mass for every group")
    t=np.array([target[n] for n in labels],dtype=float)
    if not np.isfinite(t).all() or min(t)<0 or abs(math.fsum(t)-1)>1e-12:
        raise ValueError("target masses must be nonnegative and sum to one")
    t/=math.fsum(t)
    weights=np.asarray(goal.get("row_weights",np.ones(len(logp))),dtype=float)
    if weights.shape!=(len(logp),) or not np.isfinite(weights).all() or min(weights)<0 or not np.any(weights>0):
        raise ValueError("each measured row needs a nonnegative context weight")
    weights=weights/weights.max()
    weights/=math.fsum(weights)
    columns=np.flatnonzero(t>0)
    ta=t[columns]
    used=weights>0
    log_weights=np.log(weights[used])
    tolerance=float(goal.get("tolerance",1e-10))
    limit=goal.get("max_iterations",1000)
    if not math.isfinite(tolerance) or tolerance<=0 or type(limit) is not int or limit<1:
        raise ValueError("supply a positive tolerance and iteration limit")
    shift=np.zeros(len(columns))
    for iteration in range(1,limit+1):
        logq,logz=_tilt(logp,columns,shift,law.get("contrast_expansions",{}))
        mean_log=logsumexp(logq[used]+log_weights[:,None],axis=0)
        mean=np.exp(mean_log)
        error=float(np.max(abs(mean-ta)))
        if error<=tolerance or iteration==limit:
            break
        shift+=np.log(ta)-mean_log
        shift-=shift[0]
    # Redistribute each surplus column proportionally over rows, then fill deficient columns.
    # This supplies a separate feasible primal witness, even after an early iteration stop.
    q=np.exp(logq)
    surplus=np.maximum(mean-ta,0.)
    take=np.divide(surplus,mean,out=np.zeros_like(mean),where=mean>0)
    removed=q*take
    corrected=q-removed
    deficit=np.maximum(ta-mean,0.)
    if deficit.sum()>0:
        corrected+=removed.sum(axis=1,keepdims=True)*(deficit/deficit.sum())
    primal=float(weights@(xlogy(corrected,corrected)-corrected*logp[:,columns]).sum(axis=1))
    dual=float(ta@shift-weights@logz)
    return dict(schema=_SHIFT_SCHEMA,subject=law["subject"],law_sha256=identity(law),partition_sha256=law["partition_sha256"],
                shifts={k:float(v) for k,v in zip((labels[i] for i in columns),shift,strict=True)},
                excluded=[n for n,v in zip(labels,t) if v==0],
                fit=dict(status="converged" if error<=tolerance else "iteration_limit",iterations=iteration,
                         max_mass_error=error,dual_lower_nats=dual,primal_nats=primal,
                         primal_mass_residual=float(np.max(abs(weights@corrected-ta))),
                         primal_row_residual=float(np.max(abs(corrected.sum(axis=1)-1))),
                         numerical_duality_gap=primal-dual))


def response(law,program):
    logp,labels=_read(law)
    shifts=program["shifts"]
    excluded=program.get("excluded",[])
    fitted=any(k in program for k in ("subject","fit","law_sha256"))
    if (program["schema"]!=_SHIFT_SCHEMA or (fitted and
            (program.get("subject")!=law["subject"] or program.get("law_sha256")!=identity(law)))
            or program["partition_sha256"]!=law["partition_sha256"] or len(set(excluded))!=len(excluded)
            or set(excluded)&shifts.keys() or set(labels)!=set(excluded)|shifts.keys() or not shifts):
        raise ValueError("shift and law must identify the same measured subject, groups and coordinates")
    columns=[i for i,n in enumerate(labels) if n in shifts]
    bias=np.array([shifts[labels[i]] for i in columns],dtype=float)
    if not np.isfinite(bias).all():
        raise ValueError("use excluded groups to declare exact zero edited mass")
    logq,_=_tilt(logp,columns,bias,law.get("contrast_expansions",{}))
    q=np.zeros_like(logp)
    q[:,columns]=np.exp(logq)
    p=np.exp(logp)
    delta=logq-logp[:,columns]
    kl=(q[:,columns]*delta).sum(axis=1)
    reverse=[None]*len(p) if excluded else (-(p[:,columns]*delta).sum(axis=1)).tolist()
    return dict(schema=_RESPONSE_SCHEMA,subject=law["subject"],partition_sha256=law["partition_sha256"],
                labels=labels,row_shape=law["row_shape"],probabilities=q.tolist(),tv=(abs(p-q).sum(axis=1)/2).tolist(),
                kl_edited_to_parent=kl.tolist(),kl_parent_to_edited=reverse,reverse_infinite=bool(excluded))
