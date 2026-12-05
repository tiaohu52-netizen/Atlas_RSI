"""Intervene on absolute position IDs while holding tokens, predictor length, and physical weights fixed."""
from collections import defaultdict
import math

import torch

from .cooperative_lineage import digest
from .nodes.generation import _last_logits,_split_output
from .transfer_fit import fixed_parent
from .transfer_gradients import PanelReader,read_panel
from .weight_coordinates import WeightCoordinates


@torch.no_grad()
def run(loaded,req,device):
    rows,panel=read_panel(req["panel"])
    shifts=req["position_offsets"]
    if not shifts or len(set(shifts))!=len(shifts) or any(type(x) is not int or x<=0 for x in shifts):
        raise ValueError("distinct positive positional offsets are required")
    if not math.isfinite(req["control_tolerance"]) or req["control_tolerance"]<0:
        raise ValueError("invalid control tolerance")
    model=loaded.model
    reader=PanelReader(model,device,req["microbatch"])
    edit=req["edit"]
    precision=req.get("calculation_dtype","native")
    if precision not in ("native","float32"):
        raise ValueError("supply native or float32 for this precision comparison")
    # Keep native parameter storage authoritative, including rounding the intervention in that storage.
    # A functional forward can separately evaluate its exactly representable values in float32.
    originals={**dict(model.named_parameters()),**dict(model.named_buffers())}
    lifted={n:p.detach().float() for n,p in originals.items() if precision=="float32" and p.dtype in (torch.float16,torch.bfloat16)}
    canonical={id(p):n for n,p in model.named_parameters()}
    names=dict(model.named_parameters(remove_duplicate=False))
    def forward(ids,pos=None):
        kwargs=dict(input_ids=ids,**reader.kwargs,**reader.tail)
        if pos is not None:
            kwargs["position_ids"]=pos
        output=(torch.func.functional_call(model,lifted,(),kwargs) if lifted else model(**kwargs))
        return _last_logits(_split_output(output)[0]).detach().cpu().double()
    by_shift={str(s):defaultdict(list) for s in shifts}
    controls=0.
    forwards=0
    with fixed_parent(loaded,req["fingerprint_chunk_bytes"],edit["expected_base_digest"]) as parent:
        with WeightCoordinates(model,edit["axes"],req["tile_elements"]) as journal:
            for indices,ids,token in reader.batches(rows):
                t=token.cpu()
                measurements=[]
                for arm in ("parent","candidate"):
                    journal.apply(edit["candidate_point"] if arm=="candidate" else [0.]*len(edit["axes"]))
                    if arm=="candidate" and digest(journal.receipts())!=edit["expected_candidate_sha256"]:
                        raise ValueError("candidate differs from its frozen stored rows")
                    for axis in edit["axes"]:
                        name=canonical[id(names[axis["parameter"]])]
                        if name in lifted:
                            sl=slice(axis.get("start",0),axis.get("stop",originals[name].numel()))
                            lifted[name].view(-1)[sl].copy_(originals[name].view(-1)[sl])
                    normal=forward(ids)
                    forwards+=1
                    logp=normal.log_softmax(-1)
                    actual=-logp.gather(1,t[:,None])[:,0]
                    out={}
                    for shift in [0,*shifts]:
                        pos=torch.arange(ids.shape[1],device=ids.device)[None,:].expand_as(ids)+shift
                        z=forward(ids,pos)
                        forwards+=1
                        if z.shape!=normal.shape or not torch.isfinite(z).all():
                            raise ValueError("positional intervention changed or invalidated the readout")
                        if not shift:
                            controls=max(controls,float((normal-z).abs().max()))
                            if controls>req["control_tolerance"]:
                                raise ValueError("explicit zero offset failed against native automatic positioning")
                        else:
                            q=z.log_softmax(-1)
                            ds=logp-q
                            out[shift]=(ds.gather(1,t[:,None])[:,0],(logp.exp()*ds).sum(1),ds.abs().amax(1))
                    measurements.append((actual,out))
                base,child=measurements
                for shift in shifts:
                    b,c=base[1][shift],child[1][shift]
                    # The target NLL change from moving positions is log p(t)-log q(t).
                    diff=c[0]-b[0]
                    for j,index in enumerate(indices):
                        by_shift[str(shift)][rows[index]["group"]].append(
                            (float(diff[j]),float(b[1][j]),float(c[1][j]),float(b[2][j]),float(c[2][j]),float((child[0]-base[0])[j])))
    def summarize(values):
        d,kb,kc,lb,lc,original=zip(*values)
        return dict(rows=len(d),mean_change_in_edit_effect=math.fsum(d)/len(d),
            rms_change_in_edit_effect=math.sqrt(math.fsum(x*x for x in d)/len(d)),max_abs_change_in_edit_effect=max(map(abs,d)),
            mean_edit_at_native_positions=math.fsum(original)/len(d),parent_position_kl=math.fsum(kb)/len(kb),
            candidate_position_kl=math.fsum(kc)/len(kc),max_parent_abs_logprob_change=max(lb),
            max_candidate_abs_logprob_change=max(lc))
    return dict(parent_sha256=parent,edits_sha256=edit["expected_candidate_sha256"],panel=panel,
                explicit_zero_max_error=controls,forwards=forwards,emitted_tokens=0,stored_state_restored=True,
                calculation_dtype=precision,additional_float32_bytes=sum(t.nbytes for t in lifted.values()),
                offsets={s:{g:summarize(vals) for g,vals in groups.items()} for s,groups in by_shift.items()})
