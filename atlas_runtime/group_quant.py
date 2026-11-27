"""Symmetric integer grids along the input dimension of a matrix."""
import re

import torch
import torch.nn.functional as F


def signed_limit(bits):
    if type(bits) is not int or not 2 <= bits <= 8:
        raise ValueError("this signed int8 container supports grids of 2 through 8 bits")
    return (1 << (bits - 1)) - 1


def encode(rows, bits, width=None):
    """Return unpadded int8 codes and one FP32 absmax scale per row and group."""
    limit = signed_limit(bits)
    if rows.ndim != 2 or not rows.numel() or not rows.is_floating_point():
        raise ValueError("expected a nonempty floating matrix")
    columns = rows.shape[1]
    width = columns if width is None else width
    if type(width) is not int or width < 1:
        raise ValueError("group width must be a positive integer")
    width = min(width, columns)
    padded = F.pad(rows.float(), (0, -columns % width)) if columns % width else rows.float()
    blocks = padded.reshape(len(rows), -1, width)
    scale = blocks.abs().amax(-1, keepdim=True) / limit
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    codes = (blocks / scale).round().clamp(-limit, limit).to(torch.int8)
    return codes.flatten(1)[:, :columns].contiguous(), scale.squeeze(-1)


def decode(codes, scales, width=None):
    width = codes.shape[1] if width is None else min(width, codes.shape[1])
    if scales.shape != (len(codes), (codes.shape[1] + width - 1) // width):
        raise ValueError("scale shape differs from the declared groups")
    if codes.shape[1] % width == 0:
        blocks = codes.reshape(len(codes), -1, width)
        return (blocks.float() * scales.unsqueeze(-1)).reshape_as(codes)
    return codes.float() * scales.repeat_interleave(width, dim=1)[:, :codes.shape[1]]


def deployment_group(declaration):
    """The W8A16 sidecar uses 1 for a per-output-row scale, and group widths otherwise."""
    fmt = declaration.get("format")
    group = declaration.get("group")
    if fmt is not None:
        match = re.fullmatch(r"int8_sym_group([1-9][0-9]*)_bf16_dequant", fmt)
        if fmt == "int8_sym_perout_bf16_dequant":
            parsed = 1
        elif match and int(match[1]) > 1:
            parsed = int(match[1])
        else:
            raise ValueError(f"unsupported W8A16 format {fmt!r}")
        if group is not None and group != parsed:
            raise ValueError("format and group describe different grids")
        group = parsed
    if group is None:
        # Unversioned adoption requests originally encoded g32 only in the trial name.
        return 32 if declaration.get("name", "").endswith("_g32") else 1
    if type(group) is not int or group < 1:
        raise ValueError("W8A16 group must be a positive integer")
    return group
