"""Recursive physical checks of candidate distribution corrections under document sampling variation."""
from collections import defaultdict
import hashlib
import math

import numpy as np
import torch

from .cooperative_lineage import digest
from .specimens.envelope import declaration,slope
from .specimens.recursive import recursive_study
from .transfer_fit import fixed_parent
from .transfer_gradients import PanelReader,document_mean,read_panel
from .transfer_readout import Readout
from .weight_coordinates import WeightCoordinates


def groups(rows):
    return [r["document"] for r in rows]


def document_risk(rows,loss,kl,multiple,folds):
    """Document-equal paired changes. The SE is descriptive after model selection."""
    docs=defaultdict(list)
    for i,r in enumerate(rows):docs[r["document"]].append(i)
    values=[];cost=[];buckets=defaultdict(list)
    if len(docs)<2 or type(folds) is not int or not 1<=folds<=len(docs):
        raise ValueError("paired standard errors require at least two documents and a valid fold count")
    for j,doc in enumerate(sorted(docs)):
        ix=docs[doc];w=np.array([rows[i].get("weight",1) for i in ix]);w=w/w.sum()
        val=float(w@np.asarray(loss)[ix])
        values.append(val);cost.append(float(w@np.asarray(kl)[ix]));buckets[j%folds].append(val)
    mean=float(np.mean(values));se=float(np.std(values,ddof=1)/math.sqrt(len(values)))
    fold_means=[float(np.mean(v)) for v in buckets.values()]
    return dict(documents=len(docs),mean=mean,se=se,upper=mean+multiple*se,kl=float(np.mean(cost)),
                target_gain=float(np.mean(cost))-mean,fold_means=fold_means,
                positions={g:document_mean([rows[i] for i in ix],[loss[i] for i in ix])
                           for g in sorted({r["group"] for r in rows})
                           for ix in [[i for i,r in enumerate(rows) if r["group"]==g]]})


def _subset(rows,n,seed):
    if type(n) is not int or not 1<=n<=len(set(groups(rows))):raise ValueError("invalid physical document budget")
    rank=sorted(set(groups(rows)),key=lambda doc:hashlib.sha256((str(seed)+":"+doc).encode()).digest())
    keep=set(rank[:n])
    return [i for i,r in enumerate(rows) if r["document"] in keep]


def update_metrics(old,new,targets):
    p=old.double().log_softmax(-1);q=new.double().log_softmax(-1)
    change=(p-q)
    kl=(p.exp()*change).sum(-1)
    return change.gather(1,targets[:,None]).flatten().cpu().numpy(),kl.cpu().numpy()


class DistributionStudy:
    def __init__(self,loaded,fit,req,device):
        self.loaded=loaded
        self.req=req
        self.reader=PanelReader(loaded.model,device,req["microbatch"])
        self.readout=Readout(loaded.model,self.reader,fit["binding"],fit["target_ids"])
        self.readout.claim_tolerance=fit["max_readout_error"]
        self.old_head_rows=self.readout.W[self.readout.ids].clone()
        self.arms={k:{n:(torch.tensor(x,dtype=torch.float32) if isinstance(x,list) else x) for n,x in v.items()}
                   for k,v in fit["basis"].items()}
        self.tile=req["tile_elements"]
        self.reduction=req["se_multiple"];self.folds=req["folds"]

    def reference_logits(self,h):
        ro=self.readout
        ref=torch.nn.functional.linear(h,ro.W,ro.b)
        # Output-head edits can be tied to the input embeddings. Reconstruct the parent's
        # frozen scores using only a snapshot of the physically eligible vocabulary rows.
        ref[:,ro.ids]=torch.nn.functional.linear(h,self.old_head_rows,None if ro.b is None else ro.b[ro.ids])
        return ref

    @torch.no_grad()
    def proposals(self,rows,bank):
        ro=self.readout
        labels=sorted(self.arms)
        gradients=defaultdict(list);curv=defaultdict(list)
        for ix,ids,y in self.reader.batches(rows):
            h=bank[ix].to(ro.W)
            z=self.reference_logits(h);p=z.double().softmax(-1)
            for k in labels:
                delta=ro.logit_delta(h,z,self.arms[k]).double()
                if "tokens" in self.arms[k]:
                    probs=p[:,ro.ids];indices=(y[:,None]==ro.ids[None,:]).double()
                    target=(indices*delta).sum(-1)
                else:
                    probs=p;target=delta.gather(1,y[:,None]).flatten()
                m=(probs*delta).sum(-1);v=(probs*delta.square()).sum(-1)-m.square()
                gradients[k].extend(zip(ix,(m-target).tolist()))
                curv[k].extend(zip(ix,v.clamp_min(0).tolist()))
        scale={};response={}
        for k in labels:
            linear=np.array([v for _,v in sorted(gradients[k])]);fisher=np.array([v for _,v in sorted(curv[k])])
            avg=document_mean(rows,linear);hess=document_mean(rows,fisher)
            if hess>0 and avg<0:
                scale[k]=1. if k.startswith("prefix_") else -avg/hess
                response[k]=(linear,fisher)
        return scale,response

    @torch.no_grad()
    def physical(self,axes,point,rows,bank):
        n=len(rows);loss=np.zeros(n);kl=np.zeros(n)
        with WeightCoordinates(self.loaded.model,axes,self.tile) as path:
            path.apply(point)
            for ix,ids,y in self.reader.batches(rows):
                h=bank[ix].to(self.readout.W)
                ref=self.reference_logits(h)
                scores=self.reader.forward(ids,True)
                loss[ix],kl[ix]=update_metrics(ref,scores,y)
            receipt=digest(path.receipts())
        return document_risk(rows,loss,kl,self.reduction,self.folds),receipt

    def choose(self,fit,rows,sel):
        ix=_subset(rows,self.req["probe_docs"],self.req["probe_seed"])
        sub=[rows[i] for i in ix]
        bank=self.readout.terminal_bank(rows);probe=bank[ix]
        prefix_records=[]
        if "repeated_prefix" in self.req:
            from .transfer_prefix import prefix_corrections
            extra,prefix_records=prefix_corrections(rows,bank,self.readout,self.req["repeated_prefix"])
            self.arms.update(extra)
        if "families" in self.req:
            self.arms={name:self.arms[name] for name in self.req["families"] if name in self.arms}
        if not self.arms:
            return dict(eligible=False,status="no_supported_family",repeated_prefixes=prefix_records,
                        selection_trials=[],reason="the requested families have no support on this fit panel",
                        forward_calls=self.reader.calls)
        scale,response=self.proposals(rows,bank)
        families=sorted(scale)
        if not families:
            return dict(eligible=False,status="no_predicted_descent",repeated_prefixes=prefix_records,
                        selection_trials=[],forward_calls=self.reader.calls)
        multipliers=self.req["scales"]
        if not multipliers or any(not math.isfinite(x) or x<=0 for x in multipliers):
            raise ValueError("positive finite trust-region multipliers are required")
        grid=[];score={};arms={}
        for j,k in enumerate(families):
            first,second=response[k]
            for t in multipliers:
                point=tuple(float(t) if i==j else 0. for i in range(len(families)))
                eta=t*scale[k]
                estimated_kl=.5*eta**2*second
                pred=document_risk(rows,eta*first+estimated_kl,estimated_kl,self.reduction,self.folds)
                grid.append(point);score[point]=pred;arms[point]=(k,t,eta)
        fields=("mean","upper","kl","target_gain")
        y={p:tuple(r[k] for k in fields) for p,r in score.items()}
        # This surrogate represents a finite table of Taylor forecasts. Nonlinear changes of a
        # tied embedding's input path are deliberately left for its physical parent to resolve.
        L=max((slope(x,y[x],z,y[z]) for i,x in enumerate(grid) for z in grid[:i]),default=0.)
        prior=declaration(y,L,families,[(0.,max(multipliers))]*len(families),{"fields":list(fields)})
        tests={}
        def measure(point):
            k,t,eta=arms[tuple(point)]
            axes=self.readout.axes(self.arms[k],eta)
            actual,identity=self.physical(axes,[1.]*len(axes),sub,probe)
            tests[tuple(point)]=dict(family=k,multiplier=t,level=eta,predicted=score[tuple(point)],probe=actual,
                                     expected_candidate_sha256=identity)
            return [actual[q] for q in fields]
        # The best virtual proposal in each distinct family receives a real counterfactual.
        # The recursive children then spend the remaining budget on points of high discrepancy.
        for k in families:
            point=min((p for p in grid if arms[p][0]==k),key=lambda p:score[p]["upper"])
            measure(point)
        protocol=self.req["recursion"]
        report=recursive_study(measure,grid,axes=families,readout={"fields":list(fields)},prior=prior,**protocol)
        if report["status"]!="ready":raise RuntimeError("physical experiment changed: "+report["status"])
        candidates=sorted(tests,key=lambda p:tests[p]["probe"]["upper"])
        # Preserve coverage of the actually tested alternatives, then fill by paired upper risk.
        best={};short=[]
        for p in candidates:best.setdefault(arms[p][0],p)
        for p in list(best.values())+candidates:
            if p not in short:short.append(p)
            if len(short)==self.req["shortlist"]:break
        sel_bank=self.readout.terminal_bank(sel);results=[]
        for p in short:
            k,t,eta=arms[p];axes=self.readout.axes(self.arms[k],eta)
            validation,ident=self.physical(axes,[1.]*len(axes),sel,sel_bank)
            if ident!=tests[p]["expected_candidate_sha256"]:raise RuntimeError("scope changed within candidate evaluation")
            results.append((dict(family=k,multiplier=t,level=eta,selection=validation,probe=tests[p]["probe"],
                                 expected_candidate_sha256=ident),axes,[1.]*len(axes)))
        previous=self.req.get("previous")
        if previous:
            with WeightCoordinates(self.loaded.model,previous["axes"],self.tile) as path:
                path.apply(previous["candidate_point"])
                if digest(path.receipts())!=previous["expected_candidate_sha256"]:
                    raise ValueError("prior edit does not replay")
            for t in self.req["previous_scales"]:
                point=[a*t for a in previous["candidate_point"]]
                actual,ident=self.physical(previous["axes"],point,sub,probe)
                validation,ident2=self.physical(previous["axes"],point,sel,sel_bank)
                if ident!=ident2:raise RuntimeError("prior candidate changed")
                results.append((dict(family="previous",multiplier=t,level=t,probe=actual,selection=validation,
                                     expected_candidate_sha256=ident),previous["axes"],point))
        eligible=[arm for arm in results if arm[0]["selection"]["upper"]<0 and max(arm[0]["selection"]["fold_means"])<0]
        choice,axes,point=min(eligible or results,key=lambda arm:arm[0]["selection"]["upper"])
        with WeightCoordinates(self.loaded.model,axes,self.tile) as path:
            path.apply(point);edits=path.receipts()
        if digest(edits)!=choice["expected_candidate_sha256"]:raise RuntimeError("frozen choice failed replay")
        return dict(axes=axes,candidate_point=point,edits=edits,expected_candidate_sha256=digest(edits),selected=choice,
                    eligible=bool(eligible),selection_trials=[r for r,_,_ in results],probe_trials=list(tests.values()),
                    scale=scale,model_binding=fit["binding"],target_ids=fit["target_ids"],
                    readout_max_error=self.readout.max_error,forward_calls=self.reader.calls,
                    repeated_prefixes=prefix_records,
                    probe_documents=sorted(set(groups(sub))),
                    recursion={k:report[k] for k in ("parent_calls","virtual_calls","prior_status","root_repeat_error","requested_depth")},
                    rounds=[dict(point=r["point"],phase=r["phase"],prior_error=r.get("prior_error"),
                                 observed=r.get("observed"),virtual_queries=len(r["virtual_nodes"])) for r in report["rounds"]])


def solve(loaded,req,device):
    fit=req["fit_readings"];rows,receipt=read_panel(req["fit"]);sel,selection_receipt=read_panel(req["selection"])
    if receipt!=fit["fit_receipt"] or set(groups(rows)).intersection(groups(sel)):raise ValueError("invalid data split")
    with fixed_parent(loaded,req["fingerprint_chunk_bytes"],fit["parent_sha256"]) as parent,torch.no_grad():
        study=DistributionStudy(loaded,fit,req,device)
        r=study.choose(fit,rows,sel)
    return dict(r,expected_base_digest=parent,expected_weight_chain=parent,fit_receipt=receipt,
                selection_receipt=selection_receipt,fit_readings_sha256=digest(fit))
