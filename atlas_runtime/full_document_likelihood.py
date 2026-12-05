"""Paired all-token scores on complete documents under one frozen parameter intervention."""
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .cooperative_lineage import digest
from .cooperative_measure import isolate_torch_rng
from .loop_graph_profile import suspend_graph
from .model_identity import state_sha256
from .nodes.generation import _signature
from .parameter_edit import ParameterEditRestoreError
from .specimens.readouts import child
from .stream_training_loss import _call, _inputs, _logits
from .weight_coordinates import WeightCoordinates
from .weight_study import _volatile_buffers


def _documents(panel):
    h=hashlib.sha256()
    seen=set()
    with Path(panel["path"]).open("rb") as source:
        for line in source:
            h.update(line)
            if not line.strip():continue
            row=json.loads(line)
            key,ids=row["document"],row["tokens"]
            if not isinstance(key,str) or not key or key in seen:
                raise ValueError("each document needs a distinct identifier")
            if not isinstance(ids,list) or len(ids)<2 or any(type(i) is not int or i<0 for i in ids):
                raise ValueError("a complete document needs at least two token IDs")
            seen.add(key)
            yield key,ids
    if not seen or h.hexdigest()!=panel["sha256"].removeprefix("sha256:"):
        raise ValueError("empty or altered registered document file")


def _nll_tiles(features,head,targets,vocab_block,ledger):
    """Accumulate partition and target relative to the same final maximum in FP64."""
    if features.ndim!=2 or features.shape[1]!=head.weight.shape[1] or len(features)!=len(targets):
        raise ValueError("token features do not match the affine vocabulary readout")
    vocabulary=head.weight.shape[0]
    if int(targets.min())<0 or int(targets.max())>=vocabulary:
        raise ValueError("reference outside the observed vocabulary")
    n=len(targets)
    maximum=features.new_full((n,),-math.inf,dtype=torch.float64)
    partition=torch.zeros_like(maximum)
    correct=torch.empty_like(maximum)
    for lo in range(0,vocabulary,vocab_block):
        hi=min(vocabulary,lo+vocab_block)
        z=F.linear(features,head.weight[lo:hi],head.bias[lo:hi] if head.bias is not None else None)
        wide=z.to(dtype=torch.float64)
        new=torch.maximum(maximum,wide.amax(-1))
        partition=partition*(maximum-new).exp()+(wide-new[:,None]).exp().sum(-1)
        maximum=new
        active=(targets>=lo)&(targets<hi)
        correct[active]=wide[active,targets[active]-lo]
        ledger["tiles"]+=1
        ledger["peak_projected_native_tile_bytes"]=max(ledger["peak_projected_native_tile_bytes"],z.nbytes)
        ledger["peak_fp64_tile_elements"]=max(ledger["peak_fp64_tile_elements"],wide.numel())
    losses=(maximum-correct)+partition.log()
    if not losses.isfinite().all():
        raise ValueError("nonfinite token loss")
    return losses.cpu()


def _decomposition(model,req,control):
    from .stream_training_discovery import discover_affine
    declaration=req.get("linear_readout")
    if declaration is None:
        data=discover_affine(model,{"input_ids":control},req.get("output_path"))
        if len(data["affine_paths"])!=1:
            raise NotImplementedError("needs_backend: supply a validated affine backbone, head and output path")
        declaration=data["affine_paths"][0]
    head=model.get_submodule(declaration["head"])
    if (type(head) is not torch.nn.Linear or "forward" in vars(head)
            or head._forward_hooks or head._forward_pre_hooks):
        raise NotImplementedError("needs_backend: selected readout must expose the actual unmodified affine operation")
    body=model.get_submodule(declaration["backbone"])
    def features(ids):
        options=dict(declaration.get("body_options") or {})
        if "use_cache" in (_signature(body.forward) or {}) or "use_cache" in options:
            options["use_cache"]=False
        if any(k in options and options[k] is not None for k in ("past_key_values","past_key_value")):
            raise ValueError("prefix replay must start without previous KV state")
        if declaration.get("input_style","named")=="positional":
            value=body(ids,**options)
        else:
            value=body(input_ids=ids,**options)
        for k in declaration["hidden"]:
            value=child(value,k)
        if not torch.is_tensor(value) or value.ndim!=3 or value.shape[:2]!=ids.shape:
            raise ValueError("backbone output must align with all supplied input positions")
        return value
    return declaration,features,head


def _score_document(model,features,head,tokens,seq,vocab,ledger):
    kwargs,_,_,_=_inputs(model,{"input_ids":tokens})
    ids=kwargs["input_ids"]
    losses=[]
    for start in range(0,len(tokens)-1,seq):
        stop=min(start+seq,len(tokens)-1)
        h=features(ids[:,:stop])[0,start:stop].to(head.weight.device)
        ledger["backbone_forwards"]+=1
        ledger["backbone_input_positions"]+=stop
        ledger["peak_backbone_prefix_positions"]=max(ledger["peak_backbone_prefix_positions"],stop)
        target=ids[0,start+1:stop+1].to(head.weight.device)
        losses.extend(_nll_tiles(h,head,target,vocab,ledger).tolist())
    return losses


def _coupled(rows,interval):
    draws,level,seed=interval["draws"],interval["level"],interval["seed"]
    if type(draws) is not int or draws<1 or not 0<float(level)<1:
        raise ValueError("supply a positive bootstrap size and interior coverage level")
    output={}
    for seg in next(iter(rows.values())):
        matched=[r[seg] for r in rows.values() if r[seg]["count"]]
        if not matched:
            output[seg]={"documents":0,"tokens":0}
            continue
        counts=np.array([r["count"] for r in matched],dtype=np.int64)
        base=np.array([r["parent_nll_sum"] for r in matched],dtype=np.float64)
        cand=np.array([r["candidate_nll_sum"] for r in matched],dtype=np.float64)
        diffs=np.array([r["paired_nll_sum"] for r in matched],dtype=np.float64)
        means=diffs/counts
        rng=np.random.default_rng(seed)
        samples=np.empty(draws)
        # Resample a document together with all its token-level comparisons.
        for i in range(0,draws,64):
            idx=rng.integers(len(means),size=(min(64,draws-i),len(means)))
            samples[i:i+len(idx)]=means[idx].mean(axis=1)
        alpha=(1-level)/2
        output[seg]=dict(documents=len(means),tokens=int(counts.sum()),parent_document_mean=float(np.mean(base/counts)),
              candidate_document_mean=float(np.mean(cand/counts)),document_mean_delta=float(means.mean()),
              document_interval=np.quantile(samples,[alpha,1-alpha]).tolist(),
              token_mean_delta=float(diffs.sum()/counts.sum()),parent_token_mean=float(base.sum()/counts.sum()),
              candidate_token_mean=float(cand.sum()/counts.sum()),improved_documents=int((means<0).sum()))
    return output


@torch.no_grad()
def compare(loaded,req,on_document=None):
    seq,vocab=req["sequence_block"],req["vocab_block"]
    if any(type(s) is not int or s<1 for s in (seq,vocab)) or req.get("cache_mode")!="prefix_replay":
        raise ValueError("supply positive sequence and vocabulary tile sizes and prefix_replay")
    segments={"all":[1,None],**req["segments"]}
    if "all" in req["segments"] or any(type(lo) is not int or lo<1 or (hi is not None and
                (type(hi) is not int or hi<=lo)) for lo,hi in segments.values()):
        raise ValueError("supply named half-open target-position ranges starting at position 1 or later")
    controls=req["control_sequences"]
    tolerance=float(req["control_max_abs_nll_error"])
    if not controls or not math.isfinite(tolerance) or tolerance<0:
        raise ValueError("supply dense control sequences and a finite absolute NLL tolerance")
    source_hash=hashlib.sha256()
    with Path(req["panel"]["path"]).open("rb") as f:
        for block in iter(lambda:f.read(65536),b""):
            source_hash.update(block)
    if source_hash.hexdigest()!=req["panel"]["sha256"].removeprefix("sha256:"):
        raise ValueError("registered document file failed its frozen SHA-256")
    model=loaded.model
    chunk=req.get("fingerprint_chunk_bytes",262144)
    before=state_sha256(model,chunk)
    if before!=req["expected_base_digest"]:
        raise ValueError("physical parent differs from the frozen checkpoint")
    volatile=_volatile_buffers(model,chunk)
    def verify():
        try:
            valid=state_sha256(model,chunk)==before and _volatile_buffers(model,chunk)==volatile
        except BaseException as exc:
            raise ParameterEditRestoreError("could not verify full-document model restoration") from exc
        if not valid:
            raise ParameterEditRestoreError("model state not restored after full-document scoring")
    ledger=dict(tiles=0,peak_projected_native_tile_bytes=0,peak_fp64_tile_elements=0,backbone_forwards=0,
                backbone_input_positions=0,peak_backbone_prefix_positions=0,dense_control_forwards=0,
                discovery_forwards=0,peak_dense_control_logit_bytes=0)
    checks={}
    rows={}
    include_positions=req.get("per_position",False)
    if type(include_positions) is not bool:
        raise ValueError("per_position must be boolean")
    positions={}
    try:
        with suspend_graph(loaded),isolate_torch_rng(model),WeightCoordinates(model,req["axes"],req["tile_elements"],
                                                            req.get("journal","disk")) as journal:
            discovery_count=0
            def counted(*args):
                nonlocal discovery_count
                discovery_count+=1
            hook=model.register_forward_pre_hook(counted)
            try:
                declaration,features,head=_decomposition(model,req,controls[0])
            finally:
                hook.remove()
            ledger["discovery_forwards"]=discovery_count
            def score(ids,size):
                with isolate_torch_rng(model):
                    return _score_document(model,features,head,ids,size,vocab,ledger)
            def calibrate(arm):
                readings=[]
                for ids in controls:
                    kwargs,_,_,_=_inputs(model,{"input_ids":ids})
                    with isolate_torch_rng(model):
                        logits=_logits(_call(model,kwargs),req.get("output_path"))
                    if logits.shape[:2]!=(1,len(ids)):raise ValueError("controls require all causal output positions")
                    target=kwargs["input_ids"][:,1:].reshape(-1).to(logits.device)
                    native=F.cross_entropy(logits[0,:-1].double(),target,reduction="none").cpu()
                    ledger["dense_control_forwards"]+=1
                    ledger["peak_dense_control_logit_bytes"]=max(ledger["peak_dense_control_logit_bytes"],logits.nbytes)
                    for block in sorted({min(2,seq),seq}):
                        recovered=torch.tensor(score(ids,block),dtype=torch.float64)
                        error=float((native-recovered).abs().max())
                        if not math.isfinite(error) or error>tolerance:
                            raise ValueError(f"full-document dense CE control failed: {error} > {tolerance}")
                        readings.append(dict(targets=len(target),sequence_block=block,max_abs_nll_error=error))
                checks[arm]=readings
            # Verify the exact candidate before reading any document.
            journal.apply(req["candidate_point"])
            signature=digest(journal.receipts())
            if signature!=req["expected_candidate_sha256"]:raise ValueError("candidate differs from frozen weight bytes")
            calibrate("candidate")
            journal.apply([0]*len(req["axes"]))
            calibrate("parent")
            for key,ids in _documents(req["panel"]):
                # Pair at each document: only two sets of scalar losses exist at once.
                baseline=score(ids,seq)
                journal.apply(req["candidate_point"])
                candidate=score(ids,seq)
                journal.apply([0]*len(req["axes"]))
                if len(baseline)!=len(ids)-1 or len(candidate)!=len(baseline):
                    raise ValueError("incomplete paired document")
                row={}
                for name,(lo,hi) in segments.items():
                    span=slice(lo-1,None if hi is None else hi-1)
                    x,y=baseline[span],candidate[span]
                    row[name]=dict(count=len(x),parent_nll_sum=math.fsum(x),candidate_nll_sum=math.fsum(y),
                                   paired_nll_sum=math.fsum(b-a for a,b in zip(x,y,strict=True)))
                rows[key]=row
                if include_positions:
                    positions[key]=dict(first_target_position=1,parent_nll=baseline,candidate_nll=candidate,
                                        delta_nll=[b-a for a,b in zip(baseline,candidate,strict=True)])
                if on_document:on_document(key,len(rows),len(ids)-1)
    finally:
        verify()
    extra={"position_losses":positions} if include_positions else {}
    return dict(**extra,model_sha256=before,edits_sha256=signature,linear_readout=declaration,panel_sha256=req["panel"]["sha256"],
                documents=rows,summary=_coupled(rows,req["interval"]),interval=req["interval"],controls=checks,
                cache_mode="prefix_replay",previous_kv_objects_supplied=0,sequence_block=seq,vocab_block=vocab,
                peak_scope="Peak projected tile, not total process or backbone activation memory",
                resources=ledger,stored_state_restored=True,emitted_tokens=0)
