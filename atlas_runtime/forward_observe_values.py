"""Materialize only a selected observation, preserving its native precision."""
from base64 import b64encode
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile


def plain_json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def tensor_values(tensor):
    values = tensor.detach().tolist()
    plain_json(values)  # Do not export NaN, infinity or complex as JSON numbers.
    return values


def tensor_bytes(tensor):
    import torch

    if sys.byteorder != "little" or tensor.layout != torch.strided or tensor.is_quantized:
        raise NotImplementedError("exact bytes need a dense nonquantized tensor on a little-endian host")
    dense = tensor.detach().resolve_conj().resolve_neg().cpu().contiguous()
    return dense.reshape(-1).view(torch.uint8).numpy().tobytes()


def byte_payload(raw):
    return {"encoding": "base64", "byte_order": "little", "data_base64": b64encode(raw).decode("ascii"),
            "sha256": "sha256:" + hashlib.sha256(raw).hexdigest()}


def summarize(tensor, names):
    from . import ir_fold

    identity = {"shape": list(tensor.shape), "rank": tensor.ndim, "numel": tensor.numel()}
    results, reductions = {}, []
    for name in names:
        try:
            spec = ir_fold.fold_spec(name)
        except ir_fold.FoldUnavailable as exc:
            results[name] = {"status": "needs_backend", "reason": str(exc)}
            continue
        fact = spec.get("identity")
        if fact in identity:
            results[name] = {"status": "observed", "value": identity[fact], "unit": "count",
                             "derivation": {"method": "shape_fact"}}
        elif ir_fold.needs_formula(name) or (len(spec.get("params", ())) > 1 and not spec.get("same_operand")):
            results[name] = {"status": "needs_backend", "reason": ir_fold.needs_formula(name) or
                             "formula requires multiple distinct operands"}
        else:
            reductions.append(name)
    if reductions:
        try:
            values = _real_values(tensor)
            for name, entry in ir_fold.fold_tensor(values, reductions).items():
                plain_json(entry["value"])
                derivation = entry.get("derivation") or {}
                # The full IR receipt includes the input tensor. Consumers request that separately.
                source = {key: derivation[key] for key in ("method", "provenance") if key in derivation}
                results[name] = {"status": "observed", **entry, "derivation": source}
        except (ir_fold.FoldFailed, ir_fold.FoldUnavailable, NotImplementedError) as exc:
            for name in reductions:
                results.setdefault(name, {"status": "needs_backend", "reason": str(exc)})
        except (RuntimeError, ValueError, TypeError) as exc:
            for name in reductions:
                results.setdefault(name, {"status": "error", "reason": str(exc)})
    return results


def _real_values(tensor):
    import torch

    if not tensor.numel() or tensor.is_complex() or tensor.is_quantized or tensor.layout != torch.strided:
        raise NotImplementedError("IR summaries need a nonempty dense real tensor")
    tensor = tensor.detach().cpu().resolve_neg()
    if tensor.is_floating_point():
        # Float64 is the formula engine input. PyTorch widens BF16 and FP8 without losing value precision.
        if tensor.dtype not in (torch.float64, torch.float32, torch.float16):
            tensor = tensor.to(torch.float64)
        if not torch.isfinite(tensor).all():
            raise ValueError("IR summaries require finite values")
    elif tensor.element_size() == 8:
        if any(int(float(value)) != value for value in tensor.reshape(-1).tolist()):
            raise NotImplementedError("at least one integer does not fit in the formula engine's float64 input")
    return tensor.numpy()


def write_safetensors(path, tensors):
    from safetensors.torch import save_file

    target = Path(path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, suffix=".safetensors", delete=False) as temporary:
        staged = Path(temporary.name)
    try:
        save_file(tensors, staged)
        hasher = hashlib.sha256()
        with staged.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                hasher.update(block)
        size = staged.stat().st_size
        # Publish a fully written file without replacing an existing artifact, even on a race.
        os.link(staged, target)
    finally:
        staged.unlink(missing_ok=True)
    return {"path": str(target), "sha256": f"sha256:{hasher.hexdigest()}", "file_bytes": size, "names": list(tensors)}

