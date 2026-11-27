"""A packed linear readout and measurements against a supplied full-vocabulary reference."""
import math

import numpy as np
import torch

from atlas_runtime.group_quant import decode, encode, signed_limit


def pack_codes(codes, bits):
    limit = signed_limit(bits)
    if codes.dtype != torch.int8 or codes.numel() == 0 or codes.min() < -limit or codes.max() > limit:
        raise ValueError("code outside the symmetric signed grid")
    unsigned = (codes.detach().cpu().numpy().astype(np.int16).ravel() + limit).astype(np.uint8)
    planes = (unsigned[:, None] >> np.arange(bits, dtype=np.uint8)) & 1
    return torch.from_numpy(np.packbits(planes, bitorder="little"))


def unpack_codes(packed, bits, shape):
    limit = signed_limit(bits)
    count = math.prod(shape)
    if packed.dtype != torch.uint8 or packed.ndim != 1 or packed.numel() != (count * bits + 7) // 8:
        raise ValueError("packed payload size does not match the head")
    raw = np.unpackbits(packed.cpu().numpy(), bitorder="little")
    if raw[count * bits:].any():
        raise ValueError("nonzero padding in packed codes")
    words = raw[:count * bits].reshape(count, bits) @ (1 << np.arange(bits))
    if np.any(words > 2 * limit):
        raise ValueError("reserved code in symmetric integer grid")
    return torch.from_numpy((words - limit).astype(np.int8).reshape(shape))


def activation_grid(inputs, bits):
    if bits is None:
        return inputs
    codes, scales = encode(inputs.reshape(-1, inputs.shape[-1]), bits)
    return (codes.float() * scales).reshape_as(inputs)


def compare(inputs, reference_weight, reference_logits, tensors, grid):
    """Measure a hard-decoded head, including error introduced by the deployed activation grid."""
    bits, group = grid["bits"], grid["group"]
    if type(group) is not int or group < 1:
        raise ValueError("group must be positive")
    shape = reference_weight.shape
    if inputs.ndim != 3 or reference_logits.shape != (*inputs.shape[:2], shape[0]) or inputs.shape[-1] != shape[1]:
        raise ValueError("expected sequence-aligned inputs, logits and an [output,input] weight")
    codes = unpack_codes(tensors["packed"], bits, shape)
    scales = tensors["scales"]
    if scales.dtype != torch.float32 or not torch.isfinite(scales).all() or (scales <= 0).any():
        raise ValueError("integer-grid scales must be positive finite FP32")
    weight = decode(codes, scales, group)
    diagonal = tensors.get("diagonal")
    if diagonal is not None:
        if (diagonal.shape != (shape[1],) or diagonal.dtype != torch.float32 or
                not torch.isfinite(diagonal).all() or (diagonal <= 0).any()):
            raise ValueError("invalid channel rescaling")
        scaled = inputs / diagonal
        effective_weight = weight.double() / diagonal.double()
    else:
        scaled, effective_weight = inputs, weight.double()
    deployed = activation_grid(scaled, grid.get("activation_bits")) @ weight.T
    logits = reference_logits.double()
    logp = logits.log_softmax(-1)
    p = logp.exp()
    kl = (p * (logp - deployed.double().log_softmax(-1))).sum(-1)
    if not torch.isfinite(kl).all() or kl.min() < -1e-12:
        raise ValueError("invalid full-vocabulary KL")
    per_sequence = kl.clamp_min(0).mean(-1)
    shift = deployed.double() - logits
    centered = shift - (p * shift).sum(-1, keepdim=True)
    fisher = .5 * (p * centered.square()).sum(-1)
    x = inputs.flatten(0, 1).double()
    delta = effective_weight - reference_weight.double()
    layer_mse = (x @ delta.T).square().mean()
    moment = (delta * (delta @ (x.T @ x / len(x)))).sum() / len(delta)
    metrics = dict(mean_kl_nats=float(per_sequence.mean()), worst_sequence_kl_nats=float(per_sequence.max()),
                   logit_mse=float(shift.square().mean()), fisher_kl_nats=float(fisher.mean()),
                   weight_only_logit_mse=float(layer_mse), second_moment_prediction=float(moment),
                   tensor_bytes=sum(t.nbytes for t in tensors.values()))
    return metrics, per_sequence
