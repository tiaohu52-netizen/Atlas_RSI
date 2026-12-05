"""Acquire prefix-only parent states and paired physical amplitude responses for complete token documents."""
import hashlib
import math
import os
from pathlib import Path
import tempfile

import numpy as np
import torch
import torch.nn.functional as F

from .cooperative_lineage import digest
from .cooperative_measure import isolate_torch_rng
from .full_document_likelihood import _decomposition, _documents
from .state_observations import DIRECTION_FEATURE,DIRECTION_INDEX,DIRECTION_UNDETERMINED,FEATURES,collect,row_addresses,padded_prefix,prefix_hidden
from .stream_training_loss import _call,_inputs,_logits
from .transfer_fit import fixed_parent
from .weight_coordinates import WeightCoordinates


def checksum(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""):h.update(chunk)
    return h.hexdigest()


def save_bank(path,**values):
    path=Path(path).resolve()
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=path.parent,prefix=".state-bank-")
    try:
        with os.fdopen(fd,"wb") as target:np.savez_compressed(target,**values)
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)
    return dict(path=str(path),sha256=checksum(path))


@torch.no_grad()
def measure(loaded,req,device):
    model=loaded.model;edit=req["edit"]; seq=req["sequence_block"];vocab=req["vocab_block"]
    alphas=[float(a) for a in req["amplitudes"]]
    if any(type(v) is not int or v<1 for v in (seq,vocab,req["tile_elements"])):
        raise ValueError("positive tensor tile sizes required")
    if len(set(alphas))!=len(alphas) or 0 not in alphas or 1 not in alphas or not all(map(math.isfinite,alphas)):
        raise ValueError("amplitudes must be finite and distinct, including zero and the frozen unit intervention")
    controls=req["control_sequences"];tol=req["control_max_abs_nll_error"]
    mode=req.get("prefix_shape","document")
    limit=req.get("context_limit",getattr(getattr(model,"config",None),"max_position_embeddings",None))
    pad=req.get("padding_id",0)
    if not controls or not math.isfinite(tol) or tol<0 or any(len(c)<3 for c in controls):
        raise ValueError("supply a causal prefix control of length >=3 and finite NLL tolerance")
    if checksum(req["documents"]["path"])!=req["documents"]["sha256"].removeprefix("sha256:"):
        raise ValueError("registered document file failed its digest")
    if Path(req["documents"]["path"]).resolve()==Path(req["bank_path"]).resolve():
        raise ValueError("response output and registered document input must be distinct files")
    import time
    started=time.monotonic()
    X=[];L=[];ids=[];offsets=[0];receipt={};checks=[]
    ledger=dict(backbone_forwards=0,native_control_forwards=0,discovery_forwards=0,peak_hidden_values=0,
                peak_projected_score_values=0,emitted_tokens=0)
    with fixed_parent(loaded,req["fingerprint_chunk_bytes"],edit["expected_base_digest"]),isolate_torch_rng(model):
        if edit.get("expected_weight_chain",edit["expected_base_digest"])!=edit["expected_base_digest"]:
            raise ValueError("state study requires the declared physical parent")
        def count(*args):ledger["discovery_forwards"]+=1
        hook=model.register_forward_pre_hook(count)
        try:declaration,backbone,head=_decomposition(model,req,controls[0])
        finally:hook.remove()
        selected=row_addresses(model,head,edit["axes"])
        old=head.weight[selected].detach().clone()
        with WeightCoordinates(model,edit["axes"],req["tile_elements"],req.get("journal","disk")) as journal:
            def apply(alpha):
                journal.apply([alpha*x for x in edit["candidate_point"]])
                seen=digest(journal.receipts())
                if alpha==1. and seen!=edit["expected_candidate_sha256"]:
                    raise ValueError("mapped unit direction differs from the frozen stored edit")
                k=str(alpha)
                if k in receipt and seen!=receipt[k]:raise ValueError("amplitude did not reproduce its stored bits")
                receipt[k]=seen
            apply(1.);delta=(head.weight[selected].double()-old.double()).float()
            def run(tokens,parent):
                inputs,_,_,_=_inputs(model,{"input_ids":tokens})
                full=inputs["input_ids"]
                h,calls=prefix_hidden(backbone,full[:,:-1],seq,mode,limit,pad)
                h=h.to(head.weight.device)
                ledger["backbone_forwards"]+=calls
                ledger["peak_hidden_values"]=max(ledger["peak_hidden_values"],h.numel())
                ledger["peak_projected_score_values"]=max(ledger["peak_projected_score_values"],
                            min(seq,len(h))*min(vocab,head.out_features))
                return collect(h,head,full[0,:-1].to(h.device),full[0,1:].to(h.device),selected,delta,
                               seq_block=seq,vocab_block=vocab,with_features=parent)
            for alpha in alphas:
                apply(alpha)
                for tokens in controls:
                    inputs,_,_,_=_inputs(model,{"input_ids":tokens})
                    native=_logits(_call(model,inputs),req.get("output_path"))
                    full=inputs["input_ids"]
                    original=F.cross_entropy(native[0,:-1].double(),full[0,1:].to(native.device),reduction="none").cpu().numpy()
                    dense=original
                    ledger["native_control_forwards"]+=1
                    future_error=0.
                    if mode!="document":
                        native_rows=[]
                        for pos in range(1,len(tokens)):
                            prefix_ids=full[:,:pos]
                            if mode=="fixed_blocks":prefix_ids=padded_prefix(prefix_ids,seq,limit,pad)
                            z=_logits(_call(model,{"input_ids":prefix_ids}),req.get("output_path"))[0,pos-1].double()
                            native_rows.append(float(torch.logsumexp(z-z[full[0,pos]],0)))
                            ledger["native_control_forwards"]+=1
                            if mode=="fixed_blocks" and prefix_ids.shape[1]>pos:
                                altered=prefix_ids.clone();altered[:,pos:]=(pad+1)%head.out_features
                                alternate=_logits(_call(model,{"input_ids":altered}),req.get("output_path"))[0,pos-1]
                                future_error=max(future_error,float((alternate.double()-z).abs().max()))
                                ledger["native_control_forwards"]+=1
                        dense=np.asarray(native_rows)
                        if not math.isfinite(future_error) or future_error>tol:
                            raise ValueError(f"same-shape future replacement changes a prefix score: {future_error}")
                    predicted,observed=run(tokens,alpha==0)
                    err=float(np.abs(predicted-dense).max())
                    if not math.isfinite(err) or err>tol:
                        whole=inputs["input_ids"]
                        cropped=_logits(_call(model,{"input_ids":whole[:,:-1]}),req.get("output_path"))
                        short=F.cross_entropy(cropped[0].double(),whole[0,1:].to(cropped.device),reduction="none").cpu().numpy()
                        extracted=backbone(whole[:,:-1]).to(head.weight.device)
                        reconstructed=head(extracted)
                        raise ValueError(f"dense full-logit control failed: alpha={alpha} length={len(tokens)} "
                                         f"nll_error={err} against_cropped={float(np.abs(predicted-short).max())} "
                                         f"future_truncation={float(np.abs(short-dense).max())} head_vs_native="
                                         f"{float((reconstructed.double()-cropped.double()).abs().max())} "
                                         f"weight_dtype={head.weight.dtype} hidden_dtype={extracted.dtype} "
                                         f"native_dtype={cropped.dtype} tolerance={tol}")
                    check=dict(amplitude=alpha,max_abs_nll_error=err,shape_mode=mode,
                               original_variable_shape_nll_difference=float(np.abs(dense-original).max()),
                               replaced_future_max_logit_error=future_error)
                    if alpha==0:
                        # Changing the next target while shortening the future cannot change the earlier features.
                        _,truncated=run(tokens[:-1],True)
                        prefix=observed[:len(truncated)]
                        undetermined=prefix[:,DIRECTION_INDEX]==DIRECTION_UNDETERMINED
                        if not np.array_equal(undetermined,truncated[:,DIRECTION_INDEX]==DIRECTION_UNDETERMINED):
                            raise ValueError("parent state observation status changed when removing future tokens")
                        check["prefix_feature_error"]=float(np.abs(truncated-prefix).max())
                        check["prefix_feature_undetermined"]=int(undetermined.sum())
                        if check["prefix_feature_error"]>req.get("control_max_abs_feature_error",tol):
                            raise ValueError("parent state observations changed when removing future tokens")
                    checks.append(check)
            for arm,alpha in enumerate(alphas):
                apply(alpha)
                values=[]
                for index,(name,tokens) in enumerate(_documents(req["documents"])):
                    losses,observations=run(tokens,alpha==0.)
                    if not np.isfinite(losses).all():raise ValueError("nonfinite external target loss")
                    values.append(losses)
                    if observations is not None:X.append(observations)
                    if not arm:
                        ids.append(name)
                        offsets.append(offsets[-1]+len(tokens)-1)
                    elif index>=len(ids) or name!=ids[index] or len(tokens)-1!=offsets[index+1]-offsets[index]:
                        raise ValueError("document order or length changed on second measurement")
                L.append(np.concatenate(values))
    values=np.column_stack(L)
    features=np.concatenate(X)
    undetermined=int((features[:,DIRECTION_INDEX]==DIRECTION_UNDETERMINED).sum())
    status={}
    if undetermined:
        # An undetermined direction is a named state, not a reading: it carries no measured angle.
        status[DIRECTION_FEATURE]=dict(state="undetermined",marker=DIRECTION_UNDETERMINED,readings=undetermined,
            reason=("the edited direction spans one vocabulary coordinate, so no direction geometry exists"
                    if len(selected)<2 else
                    "a projected direction stayed below the resolution floor, so its angle is undetermined"))
    ref=save_bank(req["bank_path"],features=features,losses=values,offsets=np.asarray(offsets),document_ids=np.asarray(ids),
           feature_names=np.asarray(FEATURES),amplitudes=np.asarray(alphas),parent_sha256=edit["expected_base_digest"],
           edit_sha256=edit["expected_candidate_sha256"],panel_sha256=req["documents"]["sha256"],
           prefix_shape=mode,sequence_block=seq,vocab_block=vocab,padding_id=pad)
    ledger["measurement_seconds"]=time.monotonic()-started
    return dict(bank=ref,resources=ledger,controls=checks,physical_digests=receipt,documents=len(ids),targets=len(values),
           parent_sha256=edit["expected_base_digest"],direction_sha256=edit["expected_candidate_sha256"],
           linear_readout=declaration,feature_names=FEATURES,feature_status=status,parent_restored=True,prefix_shape=mode)
