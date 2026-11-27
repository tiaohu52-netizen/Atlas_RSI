"""Absorb certified int8 weight expressions into resident linear modules.

The probe measured the quality of one value set: per-output-row symmetric int8
with ``amax(|W_row|)/127`` scales, dequantized to BF16 before the GEMM. This
module stores that expression as the resident weight (int8 quantized values and
FP32 scales), frees the BF16 tensor and binds a fused GEMV forward for single
token decode; longer sequences dequantize to the same BF16 value set and run
the reference linear. The parent weight digest does not survive absorption by
construction — the caller records the mixed-precision identity separately and
restores the original bits when a trial must return to the parent state.
"""

import hashlib
from importlib.util import find_spec
from pathlib import Path

import torch

from .group_quant import encode


def implementation_identity():
    source = Path(__file__).with_name("cuda_w8a16.py")
    return hashlib.sha256(source.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def quantize_rows(cpu_rows):
    """Reproduce the serialized expression using the exporter’s FP32 CPU arithmetic."""
    if cpu_rows.device.type != "cpu":
        raise ValueError("serialized quantization is evaluated on CPU")
    q, scales = encode(cpu_rows, 8)
    return q, scales[:, 0].contiguous()


def _quantize(weight, chunk_bytes=4 * 1024 * 1024, group=1):
    rows = max(1, chunk_bytes // (weight.shape[1] * 4))
    q = torch.empty_like(weight, dtype=torch.int8, memory_format=torch.contiguous_format)
    if group == 1:
        scale = torch.empty(weight.shape[0], dtype=torch.float32, device=weight.device)
    else:
        if weight.shape[1] % group:
            raise NotImplementedError("needs_backend: input width divisible by the group size")
        scale = torch.empty(
            weight.shape[0], weight.shape[1] // group, dtype=torch.float32, device=weight.device
        )
    for start in range(0, weight.shape[0], rows):
        part = slice(start, start + rows)
        if group == 1:
            values, scales = quantize_rows(weight[part].detach().cpu())
        else:
            values, scales = encode(weight[part].detach().cpu(), 8, group)
        q[part].copy_(values)
        scale[part].copy_(scales)
    return q, scale


def linear_weight(module):
    if not isinstance(module, torch.nn.Linear) or getattr(module.forward, "__func__", None) is not torch.nn.Linear.forward:
        raise NotImplementedError("needs_backend: standard linear forward")
    weight = module.weight
    if weight is None or weight.dim() != 2 or not weight.numel() or weight.dtype != torch.bfloat16:
        raise NotImplementedError("needs_backend: nonempty two-dimensional BF16 linear weight")
    if hasattr(module, "_atlas_wq") or hasattr(module, "_atlas_scale"):
        raise ValueError("linear module already carries quantized weights")
    return weight


def absorb(module, group=1):
    """Replace one bf16 Linear weight with its certified int8 expression.

    The original BF16 bits move to CPU so the trial can return to the exact
    parent state; assigning None keeps the parameter slot in the module's
    ordered dictionary, so the restored state dict iterates identically.
    """
    weight = linear_weight(module)
    W = weight.detach()
    q, scale = _quantize(W, group=group)
    freed = W.numel() * 2 - (q.numel() + scale.numel() * 4)
    original = W.to("cpu", copy=True)
    module.register_buffer("_atlas_wq", q)
    module.register_buffer("_atlas_scale", scale)
    module._atlas_group = group
    module._atlas_original = (original, weight.requires_grad)
    module.weight = None
    return freed, q.shape[0]


def restore(module):
    """Return the exact original BF16 weight and drop the int8 expression."""
    original = getattr(module, "_atlas_original", None)
    if original is None:
        raise ValueError("module was not absorbed")
    original, requires_grad = original
    device = module._atlas_wq.device
    module.weight = torch.nn.Parameter(
        original.to(device=device, dtype=torch.bfloat16), requires_grad=requires_grad
    )
    del module._atlas_wq
    del module._atlas_scale
    del module._atlas_group
    del module._atlas_original


def bound_forward(module):
    """Instance forward that runs the certified int8 expression."""

    triton_available = find_spec("triton") is not None

    def forward(input):
        q = module._atlas_wq
        group = getattr(module, "_atlas_group", 1)
        if (triton_available and input.is_cuda and input.device == q.device
            and input.dtype == torch.bfloat16 and input.shape == (1, 1, q.shape[1])
            and (group & (group - 1)) == 0 and q.shape[1] % group == 0
            and module.bias is None and not torch.is_grad_enabled()
        ):
            from .cuda_w8a16 import fused_gemv

            return fused_gemv(input, q, module._atlas_scale, q.shape[0], group=group)
        if group == 1:
            weight = (q.float() * module._atlas_scale[:, None]).to(torch.bfloat16)
        else:
            weight = (q.float() * module._atlas_scale.repeat_interleave(group, dim=1)).to(torch.bfloat16)
        return torch.nn.functional.linear(input, weight, module.bias)

    return forward


def resolve(model, plans, groups):
    """Resolve declared group patterns to distinct live linear modules."""
    paths = {name: mod for name, mod in model.named_modules()}
    resolved = {}
    for declaration in groups:
        found = []
        for name in paths:
            if any(pattern in name for pattern in declaration["modules"]):
                module = paths[name]
                weight = getattr(module, "weight", None)
                if (
                    not isinstance(module, torch.nn.Linear)
                    or weight is None
                    or weight.dim() != 2
                    or weight.dtype != torch.bfloat16
                ):
                    continue
                found.append(name)
        if declaration["modules"] and not found:
            raise ValueError(f"quant adoption group {declaration['name']!r} matched no linear module")
        resolved[declaration["name"]] = [paths[n] for n in sorted(found)]
    total = [m for mods in resolved.values() for m in mods]
    if len(total) != len({id(m) for m in total}):
        raise ValueError("quant adoption groups overlap on one module")
    return resolved
