"""Install a mixed-precision checkpoint as a single change to the resident model."""

import json
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import SafetensorError, safe_open

from .loop_quant_kernel import bound_forward, implementation_identity, linear_weight, quantize_rows
from .model_identity import state_sha256


def _storage(tensor):
    return tensor.device, tensor.untyped_storage().data_ptr()


def _prepare(model, declaration, checkpoint_dir, chunk_bytes):
    entries = declaration["tensors"]
    if not isinstance(entries, list) or not entries:
        raise ValueError("empty quantization declaration")
    aliases = Counter(_storage(t) for t in model.state_dict().values() if t.numel())
    staged = {}
    payload_keys = set()
    with safe_open(str(Path(checkpoint_dir) / "atlas-quant.safetensors"), framework="pt") as payload:
        for entry in entries:
            name, q_key, s_key = (entry[key] for key in ("parameter", "q", "s"))
            path, _, attr = name.rpartition(".")
            module = model.get_submodule(path)
            if attr != "weight" or module in staged or q_key == s_key or payload_keys.intersection((q_key, s_key)):
                raise ValueError(f"invalid or repeated linear weight declaration: {name!r}")
            weight = linear_weight(module).detach()
            if aliases[_storage(weight)] != 1:
                raise NotImplementedError(f"needs_backend: shared weight storage for {name!r}")
            q = payload.get_tensor(q_key)
            scale = payload.get_tensor(s_key)
            if (q.shape != weight.shape or q.dtype != torch.int8 or scale.dtype != torch.float32
                    or list(weight.shape) != entry.get("shape")):
                raise ValueError(f"sidecar shape or dtype differs for {name!r}")
            # The output head may have hundreds of thousands of rows. Bound scratch
            # space independently of its size while checking every coefficient.
            rows = max(1, chunk_bytes // (weight.shape[1] * 4))
            fallback = 32 if declaration.get("implementation") == "w8a16_group32_bf16_dequant" else 1
            group = entry.get("group", declaration.get("group", fallback))
            if type(group) is not int or group < 1 or weight.shape[1] % group:
                raise ValueError(f"invalid group width for {name!r}")
            scale_shape = (len(weight),) if group == 1 else (len(weight), weight.shape[1] // group)
            if scale.shape != scale_shape:
                raise ValueError(f"wrong scale shape for {name!r}")
            for start in range(0, weight.shape[0], rows):
                part = slice(start, start + rows)
                if group == 1:
                    expected_q, expected_scale = quantize_rows(weight[part].cpu())
                    scale_ok = torch.equal(scale[part], expected_scale)
                else:
                    grouped = weight[part].cpu().float().reshape(
                        -1, weight.shape[1] // group, group
                    )
                    expected_scale = grouped.abs().amax(dim=2, keepdim=True) / 127.0
                    expected_scale = torch.where(
                        expected_scale == 0, torch.ones_like(expected_scale), expected_scale
                    )
                    expected_q = (
                        (grouped / expected_scale)
                        .round()
                        .clamp_(-127, 127)
                        .to(torch.int8)
                        .reshape(weight[part].shape)
                    )
                    scale_ok = torch.equal(
                        scale[part], expected_scale.reshape(scale[part].shape)
                    )
                if not torch.equal(q[part], expected_q) or not scale_ok:
                    raise ValueError(f"sidecar expression for {name!r} is not the certified one")
            staged[module] = (q.to(weight.device), scale.to(weight.device), group)
            payload_keys.update((q_key, s_key))
    return staged


def _undo(module, weight, original_forward):
    module.weight = weight
    for name in ("_atlas_wq", "_atlas_scale"):
        if name in module._buffers:
            delattr(module, name)
    if original_forward is None:
        module.__dict__.pop("forward", None)
    else:
        module.forward = original_forward


@torch.no_grad()
def mount_from_declaration(loaded, declaration, checkpoint_dir, device, *, parent_digest=None,
                           chunk_bytes=4 * 1024 * 1024):
    receipt = dict(status="skipped", modules=0, freed_bytes=0, verified_tensors=0, reason=None)
    try:
        if not isinstance(declaration, dict) or declaration.get("format") != "atlas-mixed-precision-v1":
            raise ValueError("unknown mixed-precision declaration format")
        if declaration.get("implementation") not in (
            "w8a16_row_bf16_dequant",
            "w8a16_group32_bf16_dequant",
            "w8a16_grouped_bf16_dequant",
        ):
            raise NotImplementedError("needs_backend: unknown quantized weight implementation")
        signature = implementation_identity()
        if declaration.get("implementation_sha256") != signature:
            raise ValueError("quantized weight implementation differs from the declared one")
        if parent_digest is None:
            parent_digest = state_sha256(loaded.model, chunk_bytes)
        if declaration.get("source_weight_digest") != parent_digest:
            raise ValueError("resident parent weights differ from the quantization declaration")
        device = torch.device(device)
        before = torch.cuda.memory_allocated(device) if device.type == "cuda" else None
        staged = _prepare(loaded.model, declaration, checkpoint_dir, chunk_bytes)
        saved = 0
        with ExitStack() as rollback:
            for module, (q, scale, group) in staged.items():
                rollback.callback(_undo, module, module.weight, vars(module).get("forward"))
                if "_atlas_group" in vars(module):
                    rollback.callback(setattr, module, "_atlas_group", module._atlas_group)
                else:
                    rollback.callback(vars(module).pop, "_atlas_group", None)
                saved += module.weight.nbytes - q.nbytes - scale.nbytes
                module.register_buffer("_atlas_wq", q)
                module.register_buffer("_atlas_scale", scale)
                module._atlas_group = group
                module.weight = None
                module.forward = bound_forward(module)
            rollback.pop_all()
        receipt.update(status="active", modules=len(staged), verified_tensors=len(staged),
                       declared_bytes=saved, implementation_sha256=signature, source_weight_digest=parent_digest,
                       freed_bytes=before - torch.cuda.memory_allocated(device) if before is not None else None)
    except (OSError, ValueError, TypeError, AttributeError, KeyError, RuntimeError, SafetensorError) as exc:
        receipt["reason"] = str(exc)
    return receipt


def read_declaration(checkpoint_dir):
    path = Path(checkpoint_dir) / ".atlas-quantization.json"
    return json.loads(path.read_bytes()) if path.is_file() else None
