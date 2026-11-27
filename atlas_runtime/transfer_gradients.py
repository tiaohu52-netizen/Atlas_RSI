"""Batch exact next-token readings and empirical group gradients at a frozen intervention."""
from collections import defaultdict
from contextlib import contextmanager
import math

import torch

from .cooperative_lineage import digest
from .nodes.generation import _signature, _last_logits, _split_output
from .resident_research import CheckedRows
from .weight_coordinates import WeightCoordinates


def read_panel(source):
    panel = CheckedRows(source)
    rows = list(panel)
    if not rows:
        raise ValueError("at least one reference row is needed")
    for row in rows:
        if (not row["prefix"] or any(type(i) is not int or i<0 for i in row["prefix"])
                or type(row["target"]) is not int or row["target"]<0
                or not isinstance(row["document"],str) or not row["document"]
                or not isinstance(row["group"],str) or not row["group"]
                or not math.isfinite(row.get("weight",1)) or row.get("weight",1)<=0):
            raise ValueError("expected a prefix, reference target, named group/document and positive row weight")
    return rows, panel.receipt


def document_mean(rows, values):
    """Weight observations within each document, then give each represented document equal mass."""
    sums, mass = defaultdict(float), defaultdict(float)
    for row, value in zip(rows,values,strict=True):
        key, weight = row["document"], row.get("weight",1)
        sums[key] += weight*value
        mass[key] += weight
    return math.fsum(v/mass[k] for k,v in sums.items())/len(sums)


def document_weights(rows, indices):
    mass = defaultdict(float)
    for i in indices:
        mass[rows[i]["document"]] += rows[i].get("weight",1)
    return {i:rows[i].get("weight",1)/mass[rows[i]["document"]]/len(mass) for i in indices}


@contextmanager
def selected_parameters(model,names):
    """Autograd only needs the chosen leaves. Preserve the caller's flags and existing .grad."""
    params = dict(model.named_parameters(remove_duplicate=False))
    targets = {id(params[n]) for n in names}
    originals = [(p,p.requires_grad) for p in model.parameters()]
    try:
        for p,active in originals:
            if active != (id(p) in targets):
                p.requires_grad_(id(p) in targets)
        yield [params[n] for n in names]
    finally:
        for p,active in originals:
            if p.requires_grad != active:
                p.requires_grad_(active)


class PanelReader:
    def __init__(self,model,device,microbatch):
        if type(microbatch) is not int or microbatch<=0:
            raise ValueError("microbatch must be a positive integer")
        self.model, self.device, self.batch = model, device, microbatch
        self.calls = self.backwards = self.peak_scores = 0
        params = _signature(model.forward) or {}
        self.kwargs = {"use_cache":False} if "use_cache" in params else {}
        self.tail = {"logits_to_keep":1} if "logits_to_keep" in params else {}

    def forward(self,ids,tail):
        kwargs = {**self.kwargs, **(self.tail if tail else {})}
        self.calls += 1
        output = self.model(input_ids=ids,**kwargs)
        logits = _split_output(output)[0]
        if not torch.is_tensor(logits) or not logits.is_floating_point():
            raise ValueError("a differentiable floating causal logit surface is required")
        self.peak_scores = max(self.peak_scores, logits.numel())
        return _last_logits(logits) if tail else logits

    def batches(self,rows):
        by_length = defaultdict(list)
        for i,row in enumerate(rows):
            by_length[len(row["prefix"])].append(i)
        for indices in by_length.values():
            for start in range(0,len(indices),self.batch):
                batch = indices[start:start+self.batch]
                ids = torch.tensor([rows[i]["prefix"] for i in batch],device=self.device)
                target = torch.tensor([rows[i]["target"] for i in batch],device=self.device)
                yield batch,ids,target

    @staticmethod
    def nll(logits,target):
        if logits.shape[0]!=target.shape[0]:
            raise ValueError("one vocabulary row is needed per reference target")
        z = logits.to(torch.float64)
        return torch.logsumexp(z,dim=-1)-z.gather(-1,target.unsqueeze(-1)).squeeze(-1)

    @torch.no_grad()
    def losses(self,rows):
        result = [None]*len(rows)
        for indices,ids,target in self.batches(rows):
            values = self.nll(self.forward(ids,True),target).cpu().tolist()
            for i,value in zip(indices,values,strict=True):
                if not math.isfinite(value):
                    raise ValueError("nonfinite target NLL")
                result[i] = value
        return result

    def gradient_panel(self,rows,labels,names,indices):
        """Differentiate document-equal means in the same physical parameter coordinates."""
        import numpy as np
        groups = sorted(set().union(*labels))
        weights = {g:document_weights(rows,[i for i,s in enumerate(labels) if g in s]) for g in groups}
        result = {g:np.zeros(sum(len(ix) for ix in indices)) for g in groups}
        with selected_parameters(self.model,names) as params, torch.enable_grad():
            for batch,ids,target in self.batches(rows):
                values = self.nll(self.forward(ids,True),target)
                active = [g for g in groups if any(g in labels[i] for i in batch)]
                for j,g in enumerate(active):
                    w = torch.tensor([weights[g].get(i,0.) for i in batch],device=values.device,dtype=values.dtype)
                    parts = torch.autograd.grad(values@w,params,retain_graph=j+1<len(active))
                    self.backwards += 1
                    result[g] += torch.cat([part.detach().reshape(-1)[ix].cpu().double()
                                            for part,ix in zip(parts,indices,strict=True)]).numpy()
        return result

    def dense_gradient(self,rows,names,indices):
        """Each development document contributes its own mean along its longest supplied true prefix."""
        import numpy as np
        docs = defaultdict(list)
        for row in rows:
            docs[row["document"]].append(row["prefix"]+[row["target"]])
        result = np.zeros(sum(len(ix) for ix in indices))
        tokens = 0
        with selected_parameters(self.model,names) as params, torch.enable_grad():
            for seqs in docs.values():
                seq = max(seqs,key=len)
                if any(s!=seq[:len(s)] for s in seqs):
                    raise ValueError("dense prefix targets require consistent contiguous text per document")
                ids = torch.tensor([seq],device=self.device)
                logits = self.forward(ids[:,:-1],False)
                if logits.ndim!=3 or logits.shape[:2]!=(1,len(seq)-1):
                    raise ValueError("dense target gradient needs every position of the real causal forward")
                obj = torch.nn.functional.cross_entropy(logits[0],ids[0,1:],reduction="mean")/len(docs)
                parts = torch.autograd.grad(obj,params)
                self.backwards += 1
                tokens += len(seq)-1
                result += torch.cat([p.detach().reshape(-1)[ix].cpu().double()
                                     for p,ix in zip(parts,indices,strict=True)]).numpy()
                del obj,logits,parts
        return result,tokens


def parameter_space(model,axes,expand,max_coordinates):
    params = dict(model.named_parameters(remove_duplicate=False))
    original = defaultdict(set)
    for a in axes:
        name = a["parameter"]
        original[name].update(range(a.get("start",0),a.get("stop",params[name].numel())))
    if type(max_coordinates) is not int or max_coordinates<=0:
        raise ValueError("choose a positive physical coordinate budget")
    names = sorted(original)
    count = sum(params[n].numel() if expand else len(original[n]) for n in names)
    if count>max_coordinates:
        raise ValueError(f"requested parameter surface has {count} coordinates, exceeding {max_coordinates}")
    indices = [list(range(params[n].numel())) if expand else sorted(original[n]) for n in names]
    space = [(n,i) for n,ix in zip(names,indices,strict=True) for i in ix]
    return names,indices,space


def finite_probe(reader,model,rows,axes,point,tile,expected=None):
    with WeightCoordinates(model,axes,tile) as journal:
        journal.apply(point)
        receipts = journal.receipts()
        if expected is not None and digest(receipts)!=expected:
            raise ValueError("frozen intervention has different stored weight blocks")
        scores = reader.losses(rows)
    return scores,receipts
