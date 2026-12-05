"""Fit target-vocabulary row responses with disjoint unlabelled text anchors and a shuffled control."""
from collections import defaultdict
import math

import numpy as np
import torch

from .cooperative_lineage import digest
from .transfer_fit import fixed_parent
from .transport_readout import _initialize, _metrics, continuations, relative_metrics, representations
from .weight_coordinates import WeightCoordinates


@torch.no_grad()
def replay(loaded,req,device):
    """Reopen the frozen target direction on withheld contexts and compare conditional log-odds."""
    texts,nfit,tok,encoded,tok_hash=_initialize(req)
    old,signature=req["transport"],req["source_signature"]
    if (old["source_parent"]!=signature["parent"] or old["source_edit"]!=signature["edits_sha256"] or
            digest(req["anchors"])!=old["anchor_sha256"] or signature["anchor_sha256"]!=old["anchor_sha256"] or
            old["target_tokenizer_sha256"]!=tok_hash):
        raise ValueError("model, direction, text anchors or tokenizer changed since transport")
    xs,table=texts[nfit:],encoded[nfit:]
    originals={n:i for i,n in enumerate(signature["source_rows"])}
    cols=[originals[m["source"]] for m in old["mappings"]]
    ids=[m["target"] for m in old["mappings"]]
    mask=np.array(signature["valid"],dtype=bool)[nfit:,cols]
    for j,m in enumerate(old["mappings"]):
        mask[:,j]&=np.array([v==m["target"] for v in continuations(tok,xs,table,m["surface"])])
    edit=old["edit"]
    with fixed_parent(loaded,req["fingerprint_chunk_bytes"],old["target_parent"]):
        split=max(1,len(xs)//2)
        head,h,b=representations(loaded,req,table,device,split)
        w=head.weight[ids].cpu().double().numpy()
        with WeightCoordinates(loaded.model,edit["axes"],req["tile_elements"]) as journal:
            journal.apply(edit["candidate_point"])
            if digest(journal.receipts())!=edit["expected_candidate_sha256"]:raise ValueError("different stored candidate")
            _,hi,bi=representations(loaded,req,table,device,split)
            dw=head.weight[ids].cpu().double().numpy()-w
        direct=h@dw.T
        indirect=(hi-h)@w.T
        interaction=(hi-h)@dw.T
        total=hi@(w+dw).T-h@w.T
        ys=np.asarray(signature["direct"])[nfit:,cols]
        yt=np.asarray(signature["native_selected_effect"])[:,cols]
        residual=float(np.abs(direct+indirect+interaction-total).max())
        return dict(edit_sha256=edit["expected_candidate_sha256"],anchor_sha256=old["anchor_sha256"],
            direct_relative_log_odds=relative_metrics(ys,direct,mask),
            total_relative_log_odds=relative_metrics(yt,total,mask),
            upstream_plus_interaction_relative_log_odds=relative_metrics(yt-ys,indirect+interaction,mask),
            target_area_rms={label:float(np.sqrt(np.mean(a[mask]**2))) for label,a in
                             (("direct_readout",direct),("upstream",indirect),("interaction",interaction),("full",total))},
            max_additive_residual=residual,backbone_calls=2*len(xs),dense_control_calls=b["extra_root_controls"]+bi["extra_root_controls"],
            target_restored=True)


def ridge(x, y, strength):
    """Squared-error ridge, normalized by Frobenius energy divided by the smaller design dimension."""
    if not math.isfinite(strength) or strength<=0:
        raise ValueError("ridge_fraction must be finite and positive")
    scale=float(np.sum(x*x))/min(x.shape)
    if scale<=0:raise ValueError("mapping anchors have no hidden signal")
    if len(x)<x.shape[1]:
        gram=x@x.T
        gram.flat[::len(gram)+1]+=strength*scale
        return x.T@np.linalg.solve(gram,y)
    gram=x.T@x
    gram.flat[::len(gram)+1]+=strength*scale
    return np.linalg.solve(gram,x.T@y)


def fit_rows(features, response, allowed, fraction, seed):
    """Tokens whose canonical extension masks coincide share one ridge solve."""
    groups=defaultdict(list)
    for j in range(response.shape[1]):
        groups[allowed[:,j].tobytes()].append(j)
    mapped=np.empty((response.shape[1],features.shape[1]),dtype=np.float64)
    shuffled=np.empty_like(mapped)
    rng=np.random.default_rng(seed)
    for cols in groups.values():
        good=allowed[:,cols[0]]
        x=features[good]; y=response[good][:,cols]
        control=y[rng.permutation(len(y))]
        coefficients=ridge(x,np.concatenate([y,control],axis=1),fraction).T
        mapped[cols]=coefficients[:len(cols)]
        shuffled[cols]=coefficients[len(cols):]
    return mapped,shuffled


def _mapping(tok, texts, encoded, signature, nfit, min_support, width):
    if type(min_support) is not int or not 1<=min_support<=nfit:
        raise ValueError("min_fit_anchors must be a positive count within fit")
    valid=np.array(signature["valid"],dtype=bool)
    mappings=[];excluded=[]
    for j,surface in enumerate(signature["surfaces"]):
        source=signature["source_rows"][j]
        if not surface:
            excluded.append(dict(source=source,reason="no stable source continuation"))
            continue
        ids=continuations(tok,texts,encoded,surface)
        witnesses={token for i,token in enumerate(ids[:nfit]) if valid[i,j] and token is not None}
        if len(witnesses)!=1:
            excluded.append(dict(source=source,surface=surface,reason="missing or context-dependent target row on fit"))
            continue
        target=witnesses.pop()
        admissible=valid[:,j] & np.array([v==target for v in ids])
        if target>=width or int(admissible[:nfit].sum())<min_support:
            excluded.append(dict(source=source,surface=surface,reason="insufficient same-text single-token fit witnesses"))
            continue
        mappings.append((j,target,admissible))
    counts=defaultdict(int)
    for _,target,_ in mappings:counts[target]+=1
    collision=[j for j,target,_ in mappings if counts[target]>1]
    excluded += [dict(source=signature["source_rows"][j],reason="multiple source rows reached the same target row") for j in collision]
    return [row for row in mappings if row[0] not in collision],excluded


@torch.no_grad()
def fit_target(loaded,req,device):
    texts,nfit,tokenizer,encoded,tok_hash=_initialize(req)
    signature=req["source_signature"]
    if signature["anchor_sha256"]!=digest(req["anchors"]) or nfit!=signature["fit_count"]:
        raise ValueError("source and target must share identical text anchors and split")
    with fixed_parent(loaded,req["fingerprint_chunk_bytes"],req.get("expected_base_digest")) as parent:
        head,h,binding=representations(loaded,req,encoded,device,nfit)
        pairs,excluded=_mapping(tokenizer,texts,encoded,signature,nfit,req["min_fit_anchors"],head.out_features)
        if not pairs:
            raise ValueError("no identifiable corresponding vocabulary rows on this anchor panel")
        columns,ids,gates=zip(*pairs)
        valid=np.stack(gates,axis=1)
        source=np.asarray(signature["direct"],dtype=np.float64)[:,columns]
        target_before=head.weight[list(ids)].cpu().double().numpy()
        mapped,wrong=fit_rows(h[:nfit],source[:nfit],valid[:nfit],req["ridge_fraction"],req["shuffle_seed"])
        radial=np.asarray(signature["radial_coefficients"])[list(columns),None]*target_before
        anchor_means=np.asarray([source[:nfit,j][valid[:nfit,j]].mean() for j in range(len(ids))])
        constant=np.broadcast_to(anchor_means,source.shape)
        readouts={"constant_per_token":dict(fit=_metrics(source[:nfit],constant[:nfit],valid[:nfit]),
                                           holdout=_metrics(source[nfit:],constant[nfit:],valid[nfit:]))}
        native_control_calls=binding["extra_root_controls"]
        real_backbones=len(encoded)
        actual_edit=None
        for family,direction in (("learned",mapped), ("shuffled",wrong), ("radial",radial)):
            axes=[dict(parameter=binding["head"],start=t*head.in_features,stop=(t+1)*head.in_features,
                       direction=v.tolist()) for t,v in zip(ids,direction,strict=True)]
            point=[1.]*len(axes)
            with WeightCoordinates(loaded.model,axes,req["tile_elements"]) as journal:
                journal.apply(point)
                edits=journal.receipts()
                actual=head.weight[list(ids)].cpu().double().numpy()-target_before
                if family=="learned":
                    _,edited_h,other=representations(loaded,req,encoded[nfit:],device,max(1,(len(encoded)-nfit)//2))
                    real_backbones+=len(edited_h)
                    native_control_calls+=other["extra_root_controls"]
                    native=edited_h@(target_before+actual).T-h[nfit:]@target_before.T
                    actual_edit=dict(axes=axes,candidate_point=point,expected_base_digest=parent,expected_weight_chain=parent,
                                     expected_candidate_sha256=digest(edits))
            predicted=h@actual.T
            readouts[family]=dict(fit=_metrics(source[:nfit],predicted[:nfit],valid[:nfit]),
                                  holdout=_metrics(source[nfit:],predicted[nfit:],valid[nfit:]),
                                  holdout_relative_to_lexical_mean=_metrics(source[nfit:]-anchor_means,
                                       predicted[nfit:]-anchor_means,valid[nfit:]),
                                  stored_displacement_norm=float(np.linalg.norm(actual)))
            if family=="learned":
                readouts[family]["source_vs_target_total_holdout"]=_metrics(np.asarray(signature["native_selected_effect"])[:,columns],native,valid[nfit:])
                readouts[family]["source_vs_target_total_relative_log_odds"]=relative_metrics(
                    np.asarray(signature["native_selected_effect"])[:,columns],native,valid[nfit:])
                readouts[family]["source_vs_target_direct_relative_log_odds"]=relative_metrics(
                    source[nfit:],predicted[nfit:],valid[nfit:])
                readouts[family]["target_direct_vs_total_holdout"]=_metrics(native,predicted[nfit:],valid[nfit:])
        rows=[dict(surface=signature["surfaces"][j],source=signature["source_rows"][j],target=t,
                   fit_witnesses=int(gate[:nfit].sum()),holdout_witnesses=int(gate[nfit:].sum()))
              for j,t,gate in pairs]
    return dict(edit=actual_edit,source_parent=signature["parent"],source_edit=signature["edits_sha256"],
                target_parent=parent,target_tokenizer_sha256=tok_hash,source_tokenizer_sha256=signature["tokenizer_sha256"],
                anchor_sha256=signature["anchor_sha256"],fit_anchors=nfit,holdout_anchors=len(texts)-nfit,
                fit_documents=len({r["document"] for r in req["anchors"]["fit"]}),
                holdout_documents=len({r["document"] for r in req["anchors"]["holdout"]}),source_binding=signature["binding"],
                target_binding=binding,mappings=rows,excluded=excluded,readouts=readouts,ridge_fraction=req["ridge_fraction"],
                shuffle_seed=req["shuffle_seed"],min_fit_anchors=req["min_fit_anchors"],backbone_calls=real_backbones,
                dense_control_calls=native_control_calls,target_restored=True,
                scope="Unlabelled anchor-conditioned transport of direct affine row responses; source and target changes have their own physical receipts.")
