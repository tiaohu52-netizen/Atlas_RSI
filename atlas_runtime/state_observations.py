"""Pre-target scalars measured from the parent causal state and a mapped vocabulary-row direction."""
import math

import numpy as np
import torch
import torch.nn.functional as F


FEATURES = (
    "hidden.l1_over_rms", "hidden.max_over_norm", "hidden.direction_cosine",
    "output.entropy_fraction", "output.top_probability", "output.probability_margin",
    "parameter.edited_probability_mass", "parameter.expected_logit_shift",
    "parameter.shift_standard_deviation", "parameter.top_token_advantage", "parameter.output_only_kl",
    "trajectory.hidden_cosine_distance", "trajectory.hidden_log_norm_change",
    "trajectory.entropy_change", "trajectory.confidence_change", "trajectory.direction_cosine_distance",
    "trajectory.last_observed_surprisal", "trajectory.last_observed_direction_advantage",
)

DIRECTION_FEATURE="trajectory.direction_cosine_distance"
DIRECTION_INDEX=FEATURES.index(DIRECTION_FEATURE)
# A projected direction must carry this share of its attainable magnitude before its angle is a reading.
DIRECTION_RESOLUTION=1e-3
# An undetermined direction carries this named state instead of a reading. It lies outside the physical
# range [0,2] of the feature, so no consumer can read it as a measured angle.
DIRECTION_UNDETERMINED=-1.
# Why an undetermined direction carries no reading: the geometry did not decide the angle.
DIRECTION_UNDETERMINED_REASON=("the projected direction stayed below the resolution floor or spans a single "
                                "vocabulary coordinate, so no direction angle was measured")


def undetermined_direction(values,names=FEATURES):
    """Locate the readings that carry the named undetermined direction state.

    One column, one marker, one decision: every consumer reads the same rows through this
    entry point, so a reading that is a named state here is never a finite reading there.
    """
    names=list(names)
    x=np.asarray(values,dtype=np.float64)
    if x.ndim==1:
        x=x.reshape(1,-1)
    mask=np.zeros(x.shape[0],dtype=bool)
    if DIRECTION_FEATURE in names:
        column=names.index(DIRECTION_FEATURE)
        if column<x.shape[1]:
            mask=x[:,column]==DIRECTION_UNDETERMINED
    return dict(mask=mask,readings=int(np.count_nonzero(mask)),feature=DIRECTION_FEATURE,
                marker=DIRECTION_UNDETERMINED,reason=DIRECTION_UNDETERMINED_REASON)


def padded_prefix(ids, block, maximum=None, fill_token=0):
    """Fix the numerical kernel shape from the current boundary, independently of future length."""
    n=ids.shape[1]
    width=((n+block-1)//block)*block
    if maximum is not None:
        if n>maximum:raise ValueError("prefix exceeds the declared model context")
        width=min(width,maximum)
    return F.pad(ids,(0,width-n),value=fill_token)


def prefix_hidden(body,ids,block,mode,maximum=None,fill_token=0):
    if mode=="document":
        return body(ids)[0],1
    if mode not in ("fixed_blocks","exact_prefix"):
        raise ValueError("prefix_shape must be document, fixed_blocks or exact_prefix")
    step=1 if mode=="exact_prefix" else block
    chunks=[]
    for start in range(0,ids.shape[1],step):
        stop=min(start+step,ids.shape[1])
        prefix=ids[:,:stop]
        if mode=="fixed_blocks":prefix=padded_prefix(prefix,block,maximum,fill_token)
        chunks.append(body(prefix)[0,start:stop].clone())
    return torch.cat(chunks,0),len(chunks)


def _cos(a,b):
    return F.cosine_similarity(a,b,dim=-1,eps=1e-12).clamp(-1,1)


def row_addresses(model,head,axes):
    from .transfer_readout import storage
    w=head.weight
    params=dict(model.named_parameters(remove_duplicate=False))
    indices=set()
    for a in axes:
        p=params[a["parameter"]]
        if storage(p)!=storage(w) or p.shape!=w.shape or p.stride()!=w.stride() or p.storage_offset()!=w.storage_offset():
            raise ValueError("this observation surface requires directions on the affine vocabulary matrix")
        first,last=a.get("start",0),a.get("stop",p.numel())
        indices.update(range(first//w.shape[1], (last-1)//w.shape[1]+1))
    return torch.tensor(sorted(indices),device=w.device,dtype=torch.long)


def partitions(h,head,target,vocab_block,features):
    """Stable max-centred log partition, entropy and top-two across all vocabulary tiles."""
    n=len(h)
    m=h.new_full((n,),-math.inf,dtype=torch.float64)
    mass=h.new_zeros(n,dtype=torch.float64)
    moment=torch.zeros_like(mass)
    picked=torch.empty_like(mass)
    top=h.new_full((n,2),-math.inf,dtype=torch.float64)
    winner=torch.zeros(n,device=h.device,dtype=torch.long)
    for start in range(0,head.out_features,vocab_block):
        stop=min(start+vocab_block,head.out_features)
        raw=F.linear(h,head.weight[start:stop],head.bias[start:stop] if head.bias is not None else None)
        z=raw.double()
        high,index=z.max(-1)
        nmax=torch.maximum(m,high)
        factor=torch.exp(m-nmax)
        centred=z-nmax[:,None]
        local=centred.exp()
        if features:
            smove=torch.where(torch.isfinite(m),m-nmax,0.)
            moment=factor*(moment+mass*smove)+(local*centred).sum(-1)
            winner=torch.where(high>top[:,0],index+start,winner)
            best=z.topk(min(2,z.shape[1]),dim=-1).values
            top=torch.cat([top,best],dim=-1).topk(2,dim=-1).values
        mass=mass*factor+local.sum(-1)
        m=nmax
        if target is not None:
            mask=(target>=start)&(target<stop)
            picked[mask]=z[mask,target[mask]-start]
    lse=m+mass.log()
    nll=(m-picked)+mass.log() if target is not None else None
    if not features:
        return nll,None
    return nll,(lse,mass.log()-moment/mass,(top-lse[:,None]).exp(),winner)


def collect(h, head, input_ids, targets, rows, delta, *, seq_block,vocab_block,with_features):
    """Each feature row t consumes only h[:t+1] and the prefix tokens up to and including t."""
    if len(input_ids)!=len(h) or (targets is not None and len(targets)!=len(h)):
        raise ValueError("hidden states, input positions and external targets must align")
    losses=[]; measurements=[]
    ws=head.weight.index_select(0,rows)
    bs=head.bias[rows] if head.bias is not None else None
    last=None
    for start in range(0,len(h),seq_block):
        x=h[start:start+seq_block].to(head.weight.device)
        target=targets[start:start+len(x)] if targets is not None else None
        nll,extra=partitions(x,head,target,vocab_block,with_features)
        if nll is not None:
            losses.append(nll.cpu())
        if not with_features:
            continue
        lse,entropy,top,winner=extra
        y=x.float()
        # The candidate's *stored* byte differences supply a sparse function on this parent state.
        direct=y@delta.T
        # The angle between two projected directions is a reading only when the geometry decides it.
        # The share is measured in float64 so that the decision cannot follow the rounding of the
        # float32 product that carries the reading itself.
        scale=y.double().norm(dim=-1)*delta.double().norm()
        rho=(y.double()@delta.double().T).norm(dim=-1)/scale.clamp_min(1e-300)
        restricted=F.linear(x,ws,bs).double()-lse[:,None]
        ps=restricted.exp()
        mass=ps.sum(-1).clamp(0.,1.)
        first=(ps*direct).sum(-1)
        variance=((ps*direct.square()).sum(-1)-first.square()).clamp_min(0.)
        other=torch.log1p(-mass)
        kl=(torch.logaddexp(other,torch.logsumexp(restricted+direct,-1))-first).clamp_min(0.)
        top_shift=(direct*(winner[:,None]==rows[None,:])).sum(-1)-first
        norm=y.norm(dim=-1).clamp_min(1e-12)
        ent=entropy/math.log(head.out_features)
        def lag(current,index):
            initial=current[:1] if last is None else last[index]
            return torch.cat((initial,current[:-1]),0)
        old_h=lag(y,0);old_direct=lag(direct,1);old_z=lag(lse,2)
        old_rho=lag(rho,7)
        ids=input_ids[start:start+len(x)]
        prev_target=(old_h*head.weight[ids].float()).sum(-1).double()
        if head.bias is not None:prev_target+=head.bias[ids].double()
        surprise=(old_z-prev_target)/math.log(head.out_features)
        prev_gain=(old_direct*(ids[:,None]==rows[None,:])).sum(-1)-lag(first,3)
        if last is None:
            surprise[0]=0.;prev_gain[0]=0.
        # One vocabulary coordinate leaves no direction geometry, and a projection below the
        # resolution floor leaves no angle. Either way the reading is undetermined, not a number.
        resolved=(rho>=DIRECTION_RESOLUTION)&(old_rho>=DIRECTION_RESOLUTION)
        if direct.shape[1]<2:
            resolved=torch.zeros_like(resolved)
        direction=1-_cos(direct,old_direct)
        if not bool(resolved.all()):
            direction=torch.where(resolved,direction,torch.full_like(direction,DIRECTION_UNDETERMINED))
        values=(y.abs().mean(-1)*math.sqrt(y.shape[-1])/norm,y.abs().amax(-1)/norm,
                _cos(y,delta.mean(0,keepdim=True)),ent,top[:,0],top[:,0]-top[:,1],mass,first,
                variance.sqrt(),top_shift,kl,1-_cos(y,old_h),norm.log()-lag(norm,4).log(),
                ent-lag(ent,5),top[:,0]-lag(top[:,0],6),direction,surprise,prev_gain)
        if last is None:
            values[11][0]=0.
            if bool(resolved[0]):values[15][0]=0.
        result=torch.stack(values,-1)
        if not torch.isfinite(result).all():
            raise ValueError("nonfinite state feature")
        measurements.append(result.float().cpu())
        last=[t[-1:].clone() for t in (y,direct,lse,first,norm,ent,top[:,0],rho)]
    return torch.cat(losses).numpy() if losses else None,torch.cat(measurements).numpy() if measurements else None
