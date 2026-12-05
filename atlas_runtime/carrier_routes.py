"""Independent input and output uses of an actually shared sparse vocabulary matrix."""
from contextlib import ExitStack
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .cooperative_lineage import digest
from .cooperative_measure import isolate_torch_rng
from .nodes.generation import _signature, _split_output


@dataclass
class Reading:
    logits: torch.Tensor
    hidden: torch.Tensor
    trajectory: torch.Tensor
    pre_norm: torch.Tensor | None


class TiedRows:
    def __init__(self, model, journal, edit, device, binding=None):
        self.model, self.journal, self.point, self.device = model, journal, edit["candidate_point"], device
        params = dict(model.named_parameters(remove_duplicate=False))
        names = dict(model.named_modules())
        binding=binding or {}
        def choose(role,getter_name):
            if role in binding:return names[binding[role]]
            getter=getattr(model,getter_name,None)
            return getter() if getter else None
        embedding,head=choose("embedding","get_input_embeddings"),choose("head","get_output_embeddings")
        if not isinstance(embedding,torch.nn.Embedding) or not isinstance(head,torch.nn.Linear):
            raise NotImplementedError("needs_backend: bind the actual embedding lookup and linear score producer")
        self.embedding, self.head = embedding, head
        self.binding = {role:next(n for n,m in names.items() if m is module)
                        for role,module in (("embedding",embedding),("head",head))}
        self.norm=names[binding["norm"]] if "norm" in binding else None
        if self.norm is not None:self.binding["norm"]=binding["norm"]
        def identity(weight):
            return (weight.device,weight.data_ptr(),weight.shape,weight.stride(),weight.dtype)
        if identity(embedding.weight)!=identity(head.weight):
            raise ValueError("input lookup and score producer must share the same matrix coordinates")
        matrix=head.weight
        selected=set()
        width=matrix.shape[1]
        for axis in edit["axes"]:
            if identity(params[axis["parameter"]])!=identity(matrix):
                raise ValueError("intervention must refer to the shared matrix")
            start,stop=axis.get("start",0),axis.get("stop",matrix.numel())
            selected.update(range(start//width,(stop-1)//width+1))
        self.ids=torch.tensor(sorted(selected),dtype=torch.long,device=matrix.device)
        self.lookup=torch.full((matrix.shape[0],),-1,dtype=torch.long,device=matrix.device)
        self.lookup[self.ids]=torch.arange(len(self.ids),device=matrix.device)
        self.original=matrix.detach().index_select(0,self.ids)
        journal.apply(self.point)
        self.signature=digest(journal.receipts())
        if self.signature!=edit["expected_candidate_sha256"]:
            raise ValueError("physical shared rows differ from the frozen candidate")
        self.changed=matrix.detach().index_select(0,self.ids)
        self.delta=self.changed.double()-self.original.double()
        self.restore()
        self.calls=0
        self.forward_kwargs={"use_cache":False} if "use_cache" in (_signature(model.forward) or {}) else {}

    def restore(self):
        self.journal.apply([0.]*len(self.point))

    def weights(self, scale):
        if scale==0:return self.original
        if scale==1:return self.changed
        value=(self.original.double()+scale*self.delta).to(self.original)
        if not torch.isfinite(value).all():raise ValueError("nonfinite interpolated matrix")
        return value

    def __call__(self, tokens, positions, *, input_scale=0., output_scale=0., physical=False, omit_row=None, offset=None, trace=False):
        """Functional arms interpolate already measured stored endpoints; physical=True uses the journaled endpoint."""
        ids=torch.tensor([tokens],device=self.device,dtype=torch.long)
        take=torch.tensor([i-1 for i in positions],device=self.device)
        kw=dict(self.forward_kwargs)
        if trace:kw["output_hidden_states"]=True
        if offset is not None:
            kw["position_ids"]=torch.arange(len(tokens),device=self.device).unsqueeze(0)+offset
        input_visits=[];head_visits=[];norm_visits=[]
        def embed_hook(module,args,out):
            if not args or args[0].shape!=ids.shape or not torch.equal(ids,args[0]):
                raise ValueError("lookup input differs from the requested token IDs")
            input_visits.append(True)
            if input_scale and not physical:
                slots=self.lookup[args[0]]
                mask=slots>=0
                changed=out.clone()
                changed[mask]=self.weights(input_scale)[slots[mask]].to(out)
                return changed
        def head_hook(module,args,out):
            if not args or args[0].shape[:2]!=ids.shape or out.shape[:2]!=ids.shape:
                raise ValueError("observed head did not produce the full requested sequence")
            hidden=args[0][:,take,:][0].detach().clone()
            scores=out
            if output_scale and not physical:
                # Change only affected output coordinates. Unedited rows retain their native arithmetic.
                scores=out.clone()
                bias=None if module.bias is None else module.bias.index_select(0,self.ids)
                scores[:,:,self.ids]=F.linear(args[0],self.weights(output_scale),bias).to(out)
            head_visits.append((hidden,scores,args[0]))
            return scores
        def capture_norm(module,args,out):
            if not args or not torch.is_tensor(out) or args[0].shape[:2]!=ids.shape:
                raise ValueError("normalization tap requires aligned sequence tensors")
            norm_visits.append((args[0][0,take].detach().cpu(),out))
        try:
            if physical:
                self.journal.apply(self.point)
                if omit_row is not None:
                    slot=int(self.lookup[omit_row])
                    if slot<0:raise ValueError("knockout must omit a measured edited row")
                    self.head.weight[omit_row].copy_(self.original[slot])
            elif omit_row is not None:
                raise ValueError("row knockouts require a physical intervention")
            with ExitStack() as hooks,isolate_torch_rng(self.model):
                hooks.callback(self.embedding.register_forward_hook(embed_hook).remove)
                hooks.callback(self.head.register_forward_hook(head_hook).remove)
                if trace and self.norm is not None:
                    hooks.callback(self.norm.register_forward_hook(capture_norm).remove)
                self.calls+=1
                out=self.model(input_ids=ids,**kw)
            scores=_split_output(out)[0]
            if len(input_visits)!=1 or len(head_visits)!=1 or head_visits[0][1].data_ptr()!=scores.data_ptr() or head_visits[0][1].shape!=scores.shape:
                raise NotImplementedError("needs_backend: expected one lookup and one linear head producing the returned logits")
            trajectory=torch.empty(0)
            pre=None
            if trace:
                states=getattr(out,"hidden_states",None)
                if states is None and isinstance(out,dict):states=out.get("hidden_states")
                if not states or any(v.shape[:2]!=ids.shape for v in states):
                    raise NotImplementedError("needs_backend: position-aligned hidden state sequence")
                trajectory=torch.stack([v[0,take].detach().float().cpu() for v in states])
                if self.norm is not None:
                    h=head_visits[0][2]
                    if len(norm_visits)!=1 or norm_visits[0][1].data_ptr()!=h.data_ptr() or norm_visits[0][1].shape!=h.shape:
                        raise ValueError("normalization output is not the input of the measured score producer")
                    pre=norm_visits[0][0]
            return Reading(scores[0,take].detach().cpu(),head_visits[0][0].cpu(),trajectory,pre)
        finally:
            if physical:self.restore()
