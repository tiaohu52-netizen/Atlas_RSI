"""Compare attention weights, transported edits and actual KV state on the same causal model."""
import torch

from .attention_coordinate_weights import Coordinates, matrices
from .cache_intervention import _logits, _tokens, distribution_change
from .cache_intervention_layout import cache_tensors, fork_cache, isolated, observe
from .cooperative_lineage import digest
from .nodes.generation import _split_output
from .transfer_fit import fixed_parent


class Readout:
    def __init__(self, model, coordinates, precision):
        self.model, self.calls = model, 0
        self.lifted = {}
        self.bound = []
        if precision == "float32":
            for name, param in (*model.named_parameters(), *model.named_buffers()):
                if param.dtype in (torch.bfloat16, torch.float16):
                    self.lifted[name] = param.detach().float()
                    for block in coordinates.blocks:
                        if any(param is p for p in block.params):
                            self.bound.append((param, self.lifted[name], block))
        elif precision != "native":
            raise ValueError("calculation_dtype must be native or float32")

    def __call__(self, ids, use_cache=False, past=None):
        self.calls += 1
        args = dict(input_ids=ids, use_cache=use_cache)
        if past is not None:
            args["past_key_values"] = past
        if self.lifted:
            for p, target, block in self.bound:
                axis = block.axis_of(p)
                values = p.index_select(axis, block.ix)
                target.index_copy_(axis, block.ix, values.float())
            raw = torch.func.functional_call(self.model, self.lifted, (), args)
        else:
            raw = self.model(**args)
        logits, cache, _ = _split_output(raw)
        return _logits(logits, ids), cache


def _compare(reference, variant):
    values = distribution_change(reference, variant)
    values.pop("position_kl_nats")
    values["max_abs_logit_delta"] = float(values["max_abs_logit_delta"])
    return values


def _cache_at(cache, layout, a, c):
    slots = observe(cache_tensors, cache)
    replacements = {}
    for kind, transform in (("key", torch.linalg.inv(a).T), ("value", c)):
        slot = layout["layer"], kind
        if slot not in slots:
            raise ValueError("missing declared KV layer/role")
        t = slots[slot]
        head_axis, coord_axis = layout["head_axis"], layout["coordinate_axis"]
        if (type(head_axis) != int or type(coord_axis) != int or not -t.ndim <= head_axis < t.ndim
                or not -t.ndim <= coord_axis < t.ndim or head_axis % t.ndim == coord_axis % t.ndim):
            raise ValueError("declare distinct cache head and feature axes")
        arranged = t.movedim((head_axis, coord_axis), (-2, -1))
        h, ix = layout["kv_head"], layout[kind+"_indices"]
        if (type(h) is not int or not 0 <= h < arranged.shape[-2] or len(ix) != len(transform)
                or len(ix) != len(set(ix)) or any(type(i) != int or not 0 <= i < arranged.shape[-1] for i in ix)):
            raise ValueError("cache coordinates do not match the selected head and transform")
        changed = arranged.clone()
        v = arranged[..., h, ix].double() @ transform.T.to(t.device)
        if not torch.isfinite(v.to(t)).all():
            raise ValueError("nonfinite transported cache")
        changed[..., h, ix] = v.to(t)
        replacements[slot] = changed.movedim((-2, -1), (head_axis, coord_axis))
    return slots, replacements


def _cache_trial(read, prefix, suffix, parent_cache, base_scores, layout, a, c):
    _, fresh_cache = read(prefix, True)
    fresh_slots = observe(cache_tensors, fresh_cache)
    slots, replaced = _cache_at(parent_cache, layout, a, c)
    if fresh_slots.keys() != slots.keys():
        raise ValueError("cache topology changed")
    cache_errors = {}
    for k, actual in fresh_slots.items():
        predicted = replaced.get(k, slots[k])
        if actual.shape != predicted.shape or actual.dtype != predicted.dtype:
            raise ValueError("cache layout changed")
        cache_errors[f"{k[0]}/{k[1]}"] = float((actual.double() - predicted.double()).abs().max())
    fresh, _ = read(suffix, True, fresh_cache)
    moved, _ = read(suffix, True, isolated(parent_cache, cache_tensors, slots, replaced, fork_cache))
    stale, _ = read(suffix, True, isolated(parent_cache, cache_tensors, slots, {}, fork_cache))
    return dict(fresh_vs_parent=_compare(base_scores, fresh), moved_vs_fresh=_compare(fresh, moved),
                stale_vs_fresh=_compare(fresh, stale), per_cache_max_abs_error=cache_errors)


@torch.no_grad()
def study(loaded, req, device):
    model = loaded.model
    precision = req.get("calculation_dtype", "native")
    docs = req["documents"]
    if not docs or not req["transforms"] or len(set(d["id"] for d in docs)) != len(docs):
        raise ValueError("supply identified documents and coordinate transforms")
    measured = []
    with fixed_parent(loaded, req["fingerprint_chunk_bytes"], req.get("expected_parent")) as parent:
        coords = Coordinates(model, req["bindings"])
        transforms = {name: matrices(spec, coords) for name, spec in req["transforms"].items()}
        read = Readout(model, coords, precision)
        for doc in docs:
            ids = _tokens(doc["tokens"], device)
            if ids.shape[0] != 1:
                raise ValueError("supply one causal sequence per identified document")
            base, _ = read(ids)
            with coords.trial():
                coords.edit(req["edit"])
                edited, _ = read(ids)
            split = doc.get("cache_split")
            if split is not None:
                if type(split) is not int or not 0 < split < ids.shape[1]:
                    raise ValueError("cache_split must leave both prefix and suffix nonempty")
                prefix, suffix = ids[:, :split], ids[:, split:]
                _, cache = read(prefix, True)
                slots = observe(cache_tensors, cache)
                parent_suffix, _ = read(suffix, True, isolated(cache, cache_tensors, slots, {}, fork_cache))
            results = {}
            for name, (a, c) in transforms.items():
                partners = req["transforms"][name].get("query_partners")
                with coords.trial():
                    coords.transform(a, c, query_partners=partners)
                    mapped, _ = read(ids)
                    result = dict(parent=_compare(base, mapped), original_edit=_compare(base, edited))
                    if split is not None:
                        result["cache"] = _cache_trial(read, prefix, suffix, cache, parent_suffix, req["cache"], a, c)
                    coords.edit(req["edit"])
                    wrong, _ = read(ids)
                    result["old_edit_address"] = _compare(edited, wrong)
                with coords.trial():
                    coords.edit(req["edit"])
                    coords.transform(a, c, query_partners=partners)
                    correct, _ = read(ids)
                    result["moved_edit"] = _compare(edited, correct)
                with coords.trial():
                    coords.transform(a, c, paired=False, query_partners=partners)
                    one_side, _ = read(ids)
                    result["unpaired"] = _compare(base, one_side)
                results[name] = result
            measured.append(dict(id=doc["id"], material=doc.get("material"), tokens=ids.shape[1],
                                 tokens_sha256=digest(doc["tokens"]), cache_split=split, transforms=results))
    return dict(parent_sha256=parent, restored_parent=True, calculation_dtype=precision,
                calculation_lifted_bytes=sum(t.nbytes for t in read.lifted.values()),
                bindings=req["bindings"], edits=req["edit"], transforms=req["transforms"],
                weight_dtypes=sorted({str(p.dtype) for b in coords.blocks for p in b.params}),
                forwards=read.calls, emitted_tokens=0, documents=measured)

