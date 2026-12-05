"""Transport a physical output-row intervention through responses on shared text anchors."""
import hashlib
import math
from pathlib import Path

import numpy as np
import torch

from .cooperative_lineage import digest
from .full_document_likelihood import _decomposition
from .transfer_fit import fixed_parent
from .transfer_gradients import PanelReader
from .weight_coordinates import WeightCoordinates


def _file_digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return "sha256:" + h.hexdigest()


def anchors(panel):
    rows = panel["fit"] + panel["holdout"]
    if not panel["fit"] or not panel["holdout"]:
        raise ValueError("both mapping-fit and withheld text anchors are required")
    documents = [set(r["document"] for r in panel[key]) for key in ("fit", "holdout")]
    if documents[0] & documents[1] or len({r["text"] for r in rows}) != len(rows):
        raise ValueError("anchor partitions must have disjoint documents and distinct raw prefixes")
    if not all(isinstance(r["text"], str) and r["text"] and isinstance(r["document"], str)
               and r["document"] for r in rows):
        raise ValueError("anchors need nonempty document identities and raw text")
    return [r["text"] for r in rows], len(panel["fit"])


def _decode(tokenizer, ids):
    return tokenizer.decode(ids, skip_special_tokens=False)


def _encoded(tokenizer, texts):
    encoded = [e.ids for e in tokenizer.encode_batch(texts, add_special_tokens=False)]
    if any(not ids or _decode(tokenizer, ids) != text for ids, text in zip(encoded, texts, strict=True)):
        raise ValueError("a tokenizer did not preserve the exact anchor text")
    return encoded


def continuations(tokenizer, texts, encoded, piece):
    """Return the unique appended token per anchor, or None for a merge/split or changed bytes."""
    candidates = tokenizer.encode_batch([text + piece for text in texts], add_special_tokens=False)
    return [o.ids[-1] if len(o.ids) == len(ids) + 1 and o.ids[:-1] == ids and
            _decode(tokenizer, o.ids) == text + piece else None
            for o, ids, text in zip(candidates, encoded, texts, strict=True)]


def _metrics(expected, actual, mask):
    x, y = expected[mask].astype(np.float64), actual[mask].astype(np.float64)
    if len(x) == 0:
        return {"cells": 0}
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("paired output effects must be finite")
    residual = y - x
    energy = float(x @ x)
    denominator = math.sqrt(energy * float(y @ y))
    return dict(cells=len(x), rmse=float(np.sqrt(np.mean(residual**2))), expected_rms=float(np.sqrt(np.mean(x**2))),
                squared_error_over_zero=float(residual @ residual) / energy if energy else None,
                cosine=float(x @ y) / denominator if denominator else None)


def relative_metrics(expected, actual, mask):
    """Compare log-odds changes, invariant to a common logit translation at each context."""
    count=mask.sum(axis=1,keepdims=True)
    cells=mask & (count>=2)
    def centered(array):
        reference=np.where(mask,array,0.).sum(axis=1,keepdims=True)/np.maximum(count,1)
        return array-reference
    return _metrics(centered(expected),centered(actual),cells)


@torch.no_grad()
def representations(loaded, req, encoded, device, fit_count):
    model = loaded.model
    declaration, features, head = _decomposition(model, req, encoded[0])
    name = declaration["head"] + ".weight"
    actual_names = dict(model.named_parameters(remove_duplicate=False))
    aliases = [n for n, p in actual_names.items() if p is head.weight]
    if name not in aliases:
        raise ValueError("observed readout has no directly addressable weight")
    reader = PanelReader(model, device, 1)
    h = np.empty((len(encoded), head.in_features), dtype=np.float64)
    controls = []
    for i, ids in enumerate(encoded):
        tensor = torch.tensor([ids], device=device)
        feature = features(tensor)[0, -1].to(head.weight.device)
        if i in (0, fit_count):
            z = reader.forward(tensor, True)[0]
            reconstructed = head(feature[None, :])[0]
            difference = float((z.double() - reconstructed.double()).abs().max())
            if not math.isfinite(difference) or difference > req["max_control_error"]:
                raise ValueError(f"last-position vocabulary head reconstruction failed: {difference}")
            controls.append(difference)
        h[i] = feature.cpu().double().numpy()
    return head, h, dict(head=name, aliases=aliases, hidden_width=head.in_features,vocabulary=head.out_features,
                         control_errors=controls,affine_declaration=declaration, extra_root_controls=reader.calls)


def _initialize(req):
    from tokenizers import Tokenizer
    texts, nfit = anchors(req["anchors"])
    path = Path(req["tokenizer"])
    tokenizer = Tokenizer.from_file(str(path))
    encoded = _encoded(tokenizer, texts)
    if not math.isfinite(req["max_control_error"]) or req["max_control_error"] < 0:
        raise ValueError("supply a finite nonnegative native readout tolerance")
    return texts, nfit, tokenizer, encoded, _file_digest(path)


def _rows_edited(model, head, axes):
    width=head.in_features
    params=dict(model.named_parameters(remove_duplicate=False))
    rows=[]
    for a in axes:
        lo,hi=a["start"],a["stop"]
        if params[a["parameter"]] is not head.weight or lo % width or hi % width:
            raise ValueError("mapping needs interventions on complete rows of the observed vocabulary head")
        rows.extend(range(lo//width,hi//width))
    if not rows or len(rows)!=len(set(rows)):
        raise ValueError("output rows must be nonempty and physically disjoint")
    return rows


@torch.no_grad()
def read_source(loaded, req, device):
    texts,nfit,tok,encoded,tokenizer_hash = _initialize(req)
    edit = req["edit"]
    with fixed_parent(loaded,req["fingerprint_chunk_bytes"],edit["expected_base_digest"]) as parent:
        head,h,binding = representations(loaded,req,encoded,device,nfit)
        row_ids = _rows_edited(loaded.model,head,edit["axes"])
        originals = head.weight[row_ids].cpu().double().numpy()
        include_role=req.get("observe_input_role",False)
        if type(include_role) is not bool:
            raise ValueError("observe_input_role must be boolean")
        first_changed=0 if include_role else nfit
        if include_role and loaded.model.get_input_embeddings().weight is not head.weight:
            raise ValueError("the source role experiment expects verified shared input and output weights")
        with WeightCoordinates(loaded.model,edit["axes"],req["tile_elements"]) as journal:
            journal.apply(edit["candidate_point"])
            signature=digest(journal.receipts())
            if signature!=edit["expected_candidate_sha256"]:
                raise ValueError("source intervention differs from frozen weight bits")
            delta=head.weight[row_ids].cpu().double().numpy()-originals
            # This intervention changes both embeddings and the head when the storage is tied.
            _,h_after,after_binding=representations(loaded,req,encoded[first_changed:],device,
                                                    max(1,(len(encoded)-first_changed)//2))
        direct=h@delta.T
        all_measured=h_after@(originals+delta).T-h[first_changed:]@originals.T
        total=all_measured[nfit-first_changed:]
        surfaces=[]
        unaddressable=[]
        for row_id in row_ids:
            observed=set()
            for text,ids in zip(texts[:nfit],encoded[:nfit],strict=True):
                now=_decode(tok,[*ids,row_id])
                if now.startswith(text) and len(now)>len(text):
                    observed.add(now[len(text):])
            if len(observed)!=1:
                surfaces.append(None)
                unaddressable.append(row_id)
            else:
                surfaces.append(observed.pop())
        valid=np.zeros((len(texts),len(row_ids)),dtype=bool)
        for j,surface in enumerate(surfaces):
            if surface is not None:
                valid[:,j]=[x==row_ids[j] for x in continuations(tok,texts,encoded,surface)]
        energy=np.sum(originals**2,axis=1)
        radial=np.divide(np.sum(delta*originals,axis=1),energy,out=np.zeros_like(energy),where=energy>0)
    extra = {"input_role":dict(original_embedding_rows=originals.tolist(),stored_input_delta=delta.tolist(),
                               measured_total=all_measured.tolist())} if include_role else {}
    return dict(**extra,parent=parent,edits_sha256=signature,tokenizer_sha256=tokenizer_hash,binding=binding,
                anchor_sha256=digest(req["anchors"]),fit_count=nfit,source_rows=row_ids,surfaces=surfaces,
                unaddressable_rows=unaddressable,direct=direct.tolist(),native_selected_effect=total.tolist(),
                radial_coefficients=radial.tolist(),valid=valid.tolist(),
                direct_vs_total_withheld=_metrics(total,direct[nfit:],valid[nfit:]),
                backbone_calls=len(encoded)+len(encoded)-first_changed,
                dense_control_calls=binding["extra_root_controls"]+after_binding["extra_root_controls"],
                source_restored=True)
