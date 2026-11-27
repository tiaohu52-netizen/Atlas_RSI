"""Weighted next-token objectives and a differentiable, vocabulary-tiled linear cross entropy."""
import math

import torch
import torch.nn.functional as F

from .nodes.generation import _signature, _split_output
from .output_head import _scores


def _working_dtype(dtype):
    return torch.float64 if dtype == torch.float64 else torch.float32


class _LinearNLL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, bias, targets, masses, block, ledger):
        # Work with each physical affine output in its native dtype before normalizing.
        dtype = _working_dtype(hidden.dtype)
        # Keep just one wide normalizer per position. Repeated FP32 logaddexp across many
        # small tiles otherwise biases even the uniform distribution.
        logz = hidden.new_full((len(hidden),), -torch.inf, dtype=torch.float64)
        correct = hidden.new_zeros((len(hidden),), dtype=dtype)
        for start in range(0, len(weight), block):
            stop = min(start + block, len(weight))
            z = F.linear(hidden, weight[start:stop], bias[start:stop] if bias is not None else None).to(dtype)
            if ledger is not None:
                ledger["forward_tiles"] += 1
                ledger["peak_logit_tile_bytes"] = max(ledger["peak_logit_tile_bytes"], z.nbytes)
                ledger["peak_dense_logit_equivalent_bytes"] = max(ledger["peak_dense_logit_equivalent_bytes"],
                                                                  len(hidden)*len(weight)*z.element_size())
            logz = torch.logaddexp(logz, torch.logsumexp(z, -1).double())
            here = (targets >= start) & (targets < stop)
            correct[here] = z[here, targets[here] - start]
        ctx.block = block
        ctx.ledger = ledger
        ctx.save_for_backward(hidden, weight, bias, targets, masses, logz)
        return ((logz - correct).double() * masses).sum()

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, multiplier):
        hidden, weight, bias, targets, masses, logz = ctx.saved_tensors
        need_hidden, need_weight, need_bias = ctx.needs_input_grad[:3]
        dtype = _working_dtype(hidden.dtype)
        dh = torch.zeros_like(hidden, dtype=dtype) if need_hidden else None
        logz = logz.to(dtype)
        dw = torch.empty_like(weight) if need_weight else None
        db = torch.empty_like(bias) if need_bias else None
        for start in range(0, len(weight), ctx.block):
            stop = min(start + ctx.block, len(weight))
            w = weight[start:stop]
            z = F.linear(hidden, w, bias[start:stop] if bias is not None else None).to(logz.dtype)
            if ctx.ledger is not None:
                ctx.ledger["backward_recomputed_tiles"] += 1
            delta = (z-logz[:, None]).exp()
            here = (targets >= start) & (targets < stop)
            delta[here, targets[here]-start] -= 1
            delta = (delta * (masses * multiplier).to(logz.dtype)[:, None]).to(hidden.dtype)
            if need_hidden:
                dh.addmm_(delta.to(logz.dtype), w.to(logz.dtype))
            if need_weight:
                dw[start:stop] = delta.T @ hidden
            if need_bias:
                db[start:stop] = delta.sum(0)
        return dh.to(hidden.dtype) if need_hidden else None, dw, db, None, None, None, None


def linear_nll_sum(hidden, weight, bias, targets, masses, vocab_block, ledger=None):
    """First-order weighted NLL for a declared affine head; backward recomputes each vocabulary tile."""
    if type(vocab_block) is not int or vocab_block < 1:
        raise ValueError("vocab_block must be a positive integer")
    if (hidden.ndim != 2 or weight.ndim != 2 or hidden.shape[1] != weight.shape[1] or
            targets.shape != (len(hidden),) or masses.shape != targets.shape or targets.dtype != torch.long):
        raise ValueError("linear_nll_sum needs aligned features, targets, and masses")
    if targets.numel() and (targets.min() < 0 or targets.max() >= len(weight)):
        raise ValueError("target outside vocabulary")
    if torch.any(masses < 0) or not torch.isfinite(masses).all():
        raise ValueError("target masses must be nonnegative and finite")
    return _LinearNLL.apply(hidden, weight, bias, targets, masses.double(), vocab_block, ledger)


def _ids(raw, device):
    tensor = torch.as_tensor(raw, device=device)
    if tensor.dtype == torch.bool or tensor.is_floating_point() or tensor.is_complex():
        raise ValueError("token IDs and labels must be integers")
    return tensor.long()


def _inputs(model, row):
    getter = getattr(model, "get_input_embeddings", None)
    # Parameter iteration is sufficient for a single device; multi-device models can expose the entry device.
    embedding = None
    if getter is not None:
        try:
            embedding = getter()
        except NotImplementedError:
            pass
    device = getattr(getattr(embedding, "weight", None), "device", None)
    if device is None:
        device = next(model.parameters()).device
    ids = _ids(row["input_ids"], device)
    if ids.ndim == 1:
        ids = ids.unsqueeze(0)
    if ids.ndim != 2 or not len(ids) or ids.shape[1] < 2:
        raise ValueError("a causal microbatch must have at least two token positions per sequence")
    labels = _ids(row["labels"], device) if "labels" in row else ids
    labels = labels.unsqueeze(0) if labels.ndim == 1 else labels
    if labels.shape != ids.shape or torch.any((labels < 0) & (labels != -100)):
        raise ValueError("causal labels must be token-aligned and use -100 for ignored targets")
    scale = float(row.get("weight", 1.0))
    if not math.isfinite(scale) or scale < 0:
        raise ValueError("invalid microbatch weight")
    masses = torch.ones_like(ids, dtype=torch.float64)
    if "weights" in row:
        masses = torch.as_tensor(row["weights"], device=device, dtype=torch.float64)
        masses = masses.unsqueeze(0) if masses.ndim == 1 else masses
        if masses.shape != ids.shape or torch.any(masses < 0) or not masses.isfinite().all():
            raise ValueError("token weights must be nonnegative, finite and aligned with the input")
    mass = masses[:, 1:] * scale
    kwargs = {"input_ids": ids}
    if "attention_mask" in row:
        mask = torch.as_tensor(row["attention_mask"], device=device)
        mask = mask.unsqueeze(0) if mask.ndim == 1 else mask
        if mask.shape != ids.shape or not ((mask == 0) | (mask == 1)).all():
            raise ValueError("binary attention_mask must be token-aligned")
        kwargs["attention_mask"] = mask
        mass = mass * (mask[:, :-1].bool() & mask[:, 1:].bool())
    keep = (labels[:, 1:] != -100) & (mass > 0)
    return kwargs, keep, labels[:, 1:][keep], mass[keep]


def _call(module, kwargs):
    if "use_cache" in (_signature(module.forward) or {}):
        kwargs = dict(kwargs, use_cache=False)
    return module(**kwargs)


def _logits(output, path):
    if path is not None:
        return _scores(output, path, None)
    return _split_output(output)[0]


def causal_objective(model, row, *, output_path=None):
    """Return the summed token-weighted NLL and its mass, following the real model forward."""
    kwargs, keep, targets, masses = _inputs(model, row)
    logits = _logits(_call(model, kwargs), output_path)
    if not torch.is_tensor(logits) or logits.ndim != 3 or logits.shape[:2] != kwargs["input_ids"].shape:
        raise ValueError("the causal objective needs token-aligned full-vocabulary logits")
    selected = logits[:, :-1][keep.to(logits.device)]
    losses = F.cross_entropy(selected.to(_working_dtype(selected.dtype)), targets.to(logits.device), reduction="none")
    return (losses.double() * masses.to(logits.device)).sum(), float(masses.sum())


class AffineControlMismatch(ValueError):
    pass


def linear_causal_objective(model, *, backbone, head, vocab_block, hidden, control=None,
                            input_style="named", body_options=None, output_path=None):
    """Bind an explicit affine decomposition. The caller establishes full-program equivalence."""
    body = model.get_submodule(backbone)
    readout = model.get_submodule(head)
    if (type(readout) is not torch.nn.Linear or "forward" in vars(readout) or
            readout._forward_hooks or readout._forward_pre_hooks or
            readout._backward_hooks or readout._backward_pre_hooks):
        raise NotImplementedError("needs_backend: supply the actual affine head or its differentiable objective")

    if type(vocab_block) is not int or vocab_block <= 0:
        raise ValueError("select a positive vocabulary tile size")
    ledger = dict(peak_logit_tile_bytes=0, peak_dense_logit_equivalent_bytes=0,
                  forward_tiles=0, backward_recomputed_tiles=0)
    def extract(kwargs):
        body_kwargs = dict(body_options or {})
        body_kwargs.update(kwargs)
        if input_style == "positional":
            ids = body_kwargs.pop("input_ids")
            features = body(ids, **body_kwargs)
        elif input_style == "named":
            features = _call(body, body_kwargs)
        else:
            raise ValueError("unknown token input convention")
        for key in hidden:
            features = features[key] if isinstance(features, (dict,list,tuple)) else getattr(features, key)
        if not torch.is_tensor(features) or features.ndim != 3 or features.shape[:2] != kwargs["input_ids"].shape:
            raise ValueError("the declared backbone output must be token-aligned")
        return features
    def objective(resident, row):
        if resident is not model:
            raise ValueError("the bound linear objective belongs to another model")
        kwargs, keep, targets, masses = _inputs(model, row)
        features = extract(kwargs)
        features = features[:, :-1][keep.to(features.device)].to(readout.weight.device)
        loss = linear_nll_sum(features, readout.weight, readout.bias, targets.to(features.device),
                              masses.to(features.device), vocab_block, ledger)
        return loss, float(masses.sum())
    @torch.no_grad()
    def calibration():
        if control is None:
            return {"status":"unmeasured", "scope":"declared affine head objective"}
        tolerance = float(control["max_abs_error"])
        if not math.isfinite(tolerance) or tolerance < 0:
            raise ValueError("control.max_abs_error must be nonnegative and finite")
        kwargs, _, _, _ = _inputs(model, control)
        native = _logits(_call(model, kwargs), output_path)
        features = extract(kwargs).to(readout.weight.device)
        if native.shape != (*features.shape[:-1],len(readout.weight)):
            raise AffineControlMismatch("model and declared readout have different output coordinates")
        error = 0.
        for start in range(0, len(readout.weight), vocab_block):
            stop = min(start+vocab_block, len(readout.weight))
            affine = F.linear(features, readout.weight[start:stop],
                              readout.bias[start:stop] if readout.bias is not None else None)
            diff = float((affine.double() - native[..., start:stop].to(affine.device,torch.float64)).abs().max())
            if not math.isfinite(diff) or diff > tolerance:
                raise AffineControlMismatch(f"declared affine readout differs from native logits: {diff} exceeds {tolerance}")
            error = max(error,diff)
        return dict(status="matched", max_abs_error=error, positions=features.numel()//features.shape[-1],
                    vocabulary=len(readout.weight), native_control_logit_bytes=native.nbytes,
                    scope="supplied control inputs")
    objective.atlas_forward_root = body
    objective.atlas_calibrate = calibration
    objective.atlas_tile_ledger = ledger
    return objective
