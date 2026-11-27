"""Fit output-distribution corrections from real next-token errors and conditional softmax curvature."""
from collections import Counter, defaultdict
from contextlib import ExitStack
import math

import numpy as np
import torch

from .nodes.generation import _split_output
from .output_head import declared_head
from .transfer_gradients import PanelReader


def documents(rows):
    docs=defaultdict(list)
    for row in rows:
        docs[row["document"]].append(row["prefix"]+[row["target"]])
    result={}
    for key,seqs in docs.items():
        seq=max(seqs,key=len)
        if any(sub!=seq[:len(sub)] for sub in seqs):
            raise ValueError("dense fitting requires consistent observed text per document")
        result[key]=seq
    return result


def storage(t):
    return str(t.device), t.untyped_storage().data_ptr()


@torch.no_grad()
def discover(model,reader,sample):
    names={id(m):n for n,m in model.named_modules()}
    head,_=declared_head(model)
    if not isinstance(head,torch.nn.Linear) or id(head) not in names:
        raise NotImplementedError("needs_backend: declared linear vocabulary score producer")
    hit=[];sources=[]
    def trace(name):
        def record(module,args,out):
            if torch.is_tensor(out) and out.ndim==3 and out.shape[-1]==head.in_features:
                direct=dict(module.named_parameters(recurse=False))
                if all(k in direct and direct[k].shape==(head.in_features,) for k in ("weight","bias")):
                    sources.append((name,out))
        return record
    with ExitStack() as hooks:
        for n,m in model.named_modules():
            if n and any(True for _ in m.parameters(recurse=False)):
                hooks.callback(m.register_forward_hook(trace(n)).remove)
        hooks.callback(head.register_forward_hook(lambda m,args,out:hit.append((args[0],out))).remove)
        ids=torch.tensor([sample],device=reader.device)
        returned=reader.forward(ids,False)
    if len(hit)!=1 or storage(hit[0][1])!=storage(returned):
        raise NotImplementedError("needs_backend: returned logits must be observed at a unique output projection")
    hidden=hit[0][0]
    producers=[n for n,t in sources if storage(t)==storage(hidden) and t.shape==hidden.shape and t.stride()==hidden.stride()]
    if len(producers)!=1:
        raise NotImplementedError("needs_backend: a unique affine feature producer with scale and bias")
    name=producers[0]; norm=model.get_submodule(name); path=names[id(head)]
    return dict(head=path,weight=path+".weight",norm=name,gamma=name+".weight",beta=name+".bias",
                aliases=[k for k,w in model.named_parameters(remove_duplicate=False) if storage(w)==storage(head.weight)])


class Readout:
    def __init__(self,model,reader,binding,ids):
        self.model,self.reader,self.binding=model,reader,binding
        self.head=model.get_submodule(binding["head"])
        self.norm=model.get_submodule(binding["norm"])
        self.ids=torch.tensor(ids,device=reader.device)
        self.W=self.head.weight.detach().float()
        self.b=None if self.head.bias is None else self.head.bias.detach().float()
        self.gamma=self.norm.weight.detach().float(); self.beta=self.norm.bias.detach().float()
        self.max_error=0.;self.claim_tolerance=None

    def hidden(self,ids,tail):
        stash=[]
        hook=self.head.register_forward_pre_hook(lambda m,args:stash.append(args[0].detach()))
        try:
            native=self.reader.forward(ids,tail)
        finally:
            hook.remove()
        if len(stash)!=1:raise RuntimeError("output module visits changed")
        h=stash[0][:,-1,:] if tail else stash[0]
        h=h.reshape(-1,self.W.shape[1]).float()
        native=native.reshape(-1,self.W.shape[0])
        projected=torch.nn.functional.linear(h,self.W,self.b)
        error=(native-projected).abs().max().item()
        if not math.isfinite(error) or error>self.claim_tolerance:
            raise ValueError(f"physical readout disagrees with proposed linear map ({error})")
        self.max_error=max(self.max_error,error)
        return h,native

    def normalized(self,h):
        return torch.where(self.gamma!=0,(h-self.beta)/self.gamma,0.)

    @torch.no_grad()
    def terminal_bank(self,rows):
        out=torch.empty((len(rows),self.W.shape[1]),dtype=torch.float32)
        for batch,ids,_ in self.reader.batches(rows):
            h,_=self.hidden(ids,True)
            out[batch]=h.cpu()
        return out

    @torch.no_grad()
    def fit(self,docs,rows):
        """Each complete observed prefix contributes one unit of mass, independently of its length."""
        partitions=defaultdict(lambda:defaultdict(list))
        for row in rows:partitions[row["document"]][len(row["prefix"])-1].append(row.get("weight",1.))
        width=self.W.shape[1];n=len(self.ids)
        stats={k:{"grad":torch.zeros(2*width+n*width,dtype=torch.float64),
                  "diag":torch.zeros(2*width+n*width,dtype=torch.float64),
                  "doc_square":torch.zeros(2*width+n*width,dtype=torch.float64),
                  "temp_first":0.,"temp_second":0.} for k in ("dense","terminal")}
        w2=self.W.square()
        cov=torch.zeros((width,width),dtype=torch.float64);mh=torch.zeros(width,dtype=torch.float64)
        tokens=0
        for doc,seq in docs.items():
            ids=torch.tensor([seq],device=self.reader.device)
            h,z=self.hidden(ids[:,:-1],False)
            y=ids[0,1:]; z=z.float(); h=h.float()
            npos=len(h); tokens+=npos
            h0=self.normalized(h)
            p=z.softmax(-1)
            expectation=p@self.W
            gv=expectation-self.W[y]
            fv=(p@w2-expectation.square()).clamp_min_(0.)
            psub=p[:,self.ids]
            target=(y[:,None]==self.ids[None,:]).to(psub)
            # float64 accumulates across documents; matrix operations preserve actual float readout.
            temp=(p*z).sum(-1)
            tgrad=temp-z.gather(1,y[:,None]).squeeze(1)
            tcurv=(p*(z-temp[:,None]).square()).sum(-1)
            cov+=((h.T@h)/npos).double().cpu()
            mh+=h.mean(0).double().cpu()
            for key,s in stats.items():
                weights=torch.full((npos,),1/npos,device=h.device,dtype=h.dtype)
                if key=="terminal":
                    weights.zero_()
                    for pos,ws in partitions[doc].items(): weights[pos]=sum(ws)
                    weights/=weights.sum()
                w=weights[:,None]
                token_gradient=((psub-target)*w).T@h
                token_curvature=(psub*(1-psub)*w).T@h.square()
                g=torch.cat(((gv*h0*w).sum(0),(gv*w).sum(0),token_gradient.flatten())).double().cpu()
                f=torch.cat(((fv*h0.square()*w).sum(0),(fv*w).sum(0),token_curvature.flatten())).double().cpu()
                s["grad"]+=g;s["diag"]+=f;s["doc_square"]+=g.square()
                s["temp_first"]+=float(tgrad@weights);s["temp_second"]+=float(tcurv@weights)
        N=len(docs)
        for s in stats.values():
            for k in s:s[k]/=N
        cov/=N;mh/=N
        return stats,tokens,torch.linalg.lstsq(cov,mh).solution

    def directions(self,stats,constant,N,options):
        w=self.W.shape[1]; n=len(self.ids)
        basis={}
        for source,s in stats.items():
            grad=s["grad"];diag=s["diag"]
            if s["temp_second"]>0:
                delta=-s["temp_first"]/s["temp_second"]
                basis["temperature_"+source]=dict(temperature=delta)
            se2=(s["doc_square"]-grad.square()).clamp_min(0)/max(1,N-1)
            for name,section in (("normalization",slice(0,2*w)),("token_rows",slice(2*w,None))):
                g=grad[section];curv=diag[section]
                shrink=(1-se2[section]/g.square().clamp_min(torch.finfo(g.dtype).tiny)).clamp(0,1)
                ridge=float(options["ridge_fraction"])*float(curv.mean())
                denominator=curv+ridge
                direction=torch.where(denominator>0,-g*shrink/denominator,0.)
                # Diagonal Fisher curvature gives the shape. Each subspace's true scalar
                # directional curvature will size the intervention on held-out fit prefixes.
                if direction.abs().max()>0:
                    direction/=direction.abs().max()
                    if name=="normalization":
                        basis[name+"_"+source]=dict(gamma=direction[:w].float(),beta=direction[w:].float())
                    else:
                        basis[name+"_"+source]=dict(tokens=direction.reshape(n,w).float())
                        unigram=direction.reshape(n,w)@constant
                        if unigram.abs().max()>0:
                            basis["token_prior_"+source]=dict(tokens=(unigram[:,None]*constant).float())
        return basis

    def logit_delta(self,h,z,arm):
        if "temperature" in arm:
            # A known head bias is independent of the affine features scaled before the head.
            return arm["temperature"]*(z if self.b is None else z-self.b)
        if "gamma" in arm:
            dh=self.normalized(h)*arm["gamma"].to(h)+arm["beta"].to(h)
            return dh@self.W.T
        return h@arm["tokens"].to(h).T

    def axes(self,arm,level):
        if "temperature" in arm:
            s=level*arm["temperature"]
            return [dict(parameter=self.binding[k],start=0,stop=t.numel(),direction=(t.cpu().double()*s).tolist())
                    for k,t in (("gamma",self.gamma),("beta",self.beta))]
        if "gamma" in arm:
            return [dict(parameter=self.binding[k],start=0,stop=t.numel(),direction=(t.double()*level).tolist())
                    for k,t in (("gamma",arm["gamma"]),("beta",arm["beta"]))]
        w=self.W.shape[1]
        return [dict(parameter=self.binding["weight"],start=int(i)*w,stop=(int(i)+1)*w,direction=(v.double()*level).tolist())
                for i,v in zip(self.ids.tolist(),arm["tokens"],strict=True) if torch.any(v!=0)]
