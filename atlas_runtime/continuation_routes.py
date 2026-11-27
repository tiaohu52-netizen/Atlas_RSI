"""Trace conditional-law changes to tied lookup/readout paths over an entire two-step census."""
import math

import torch
from torch.nn import functional as F

from .carrier_routes import TiedRows


class CensusRoutes:
    def __init__(self,model,journal,edit,device,options):
        self.tied=TiedRows(model,journal,edit,device,options.get("binding"))
        self.limit=float(options["max_reconstructed_score_error"])
        if not math.isfinite(self.limit) or self.limit<0:
            raise ValueError("supply a finite nonnegative readout control tolerance")
        self.max_score_error=0.
        self.hidden_errors={}
        self.root_prob={}
        self.joint_l1={"upstream_only":[], "readout_only":[]}
        self.groups={}

    def capture(self, run, ids):
        hits=[]
        lookups=[]
        def lookup(module,args,out):
            if len(args)!=1 or not torch.equal(args[0],ids):
                raise ValueError("bound input lookup differs from the submitted token IDs")
            lookups.append(True)
        def observe(module,args,out):
            if len(args)!=1 or args[0].shape[:2]!=ids.shape or out.shape[:2]!=ids.shape:
                raise ValueError("the affine output call must cover the whole token prefix")
            hits.append((args[0][:,-1].detach().clone(),out[:,-1].detach().double().clone()))
        handle=self.tied.head.register_forward_hook(observe)
        inp=self.tied.embedding.register_forward_hook(lookup)
        try:
            logits=run(ids)
        finally:
            handle.remove()
            inp.remove()
        if len(lookups)!=1 or len(hits)!=1 or not torch.equal(hits[0][1],logits):
            raise ValueError("the bound readout must produce the actual full output scores exactly once")
        return logits,hits[0][0]

    def crossed(self, ids, zp, hp, zq, hq):
        rows=self.tied.ids
        bias=self.tied.head.bias
        bias=None if bias is None else bias[rows]
        seen=(self.tied.lookup[ids]>=0).any(1)
        gap=(hp.double()-hq.double()).abs().amax(1)
        for flag,key in ((True,"contains_edited_row"),(False,"no_edited_row")):
            selected=seen==flag
            if selected.any():
                self.hidden_errors[key]=max(self.hidden_errors.get(key,0.), gap[selected].max().item())
        for k, native, h, actual, replacement in (
            ("upstream_only",zq,hq,self.tied.changed,self.tied.original),
            ("readout_only",zp,hp,self.tied.original,self.tied.changed)):
            check=F.linear(h,actual,bias).double()
            error=(check-native[:,rows]).abs().max().item()
            self.max_score_error=max(self.max_score_error,error)
            if error>self.limit:
                raise ValueError(f"reconstructed stored rows differ from actual scores by {error}")
            scores=native.clone()
            scores[:,rows]=F.linear(h,replacement,bias).double()
            yield k,scores.softmax(1)

    def root(self,ids,zp,hp,zq,hq):
        self.root_prob={k:law[0] for k,law in self.crossed(ids,zp,hp,zq,hq)}

    def branch(self,start,ids,zp,hp,zq,hq,joint_parent,extra,parent_mass):
        end=start+len(ids)
        for name,law in self.crossed(ids,zp,hp,zq,hq):
            q=self.root_prob[name][start:end,None]*law
            self.joint_l1[name].append((joint_parent-q).abs().sum().item())
        # Group by first continuation token; the common initial prefix is reported separately.
        touched=(self.tied.lookup[ids[:,-1]]>=0).cpu().numpy()
        for mask,key in ((touched,"first_token_in_edited_rows"),(~touched,"first_token_outside_edited_rows")):
            record=self.groups.setdefault(key,{"tokens":0,"parent_mass":0.,"increase_over_first_tv":0.})
            record["tokens"]+=int(mask.sum())
            record["parent_mass"]+=math.fsum(parent_mass[mask])
            record["increase_over_first_tv"]+=math.fsum(extra[mask])

    def result(self,parent_root,prefix):
        return {"selected_rows":len(self.tied.ids),"binding":self.tied.binding,
                "prefix_contains_edited_row":bool((self.tied.lookup[prefix]>=0).any()),
                "max_abs_readout_control":self.max_score_error,"control_tolerance":self.limit,
                "max_abs_pre_readout_hidden_change":self.hidden_errors,
                "first_token_groups":self.groups,
                "arms":{k:{"root_tv":float((parent_root-v).abs().sum()/2),
                           "joint_tv":math.fsum(self.joint_l1[k])/2} for k,v in self.root_prob.items()}}
