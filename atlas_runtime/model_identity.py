"""On-demand, bounded fingerprints of a resident Torch state."""

from __future__ import annotations

import hashlib
import json


def sampled_values(tensor):
    """The adapter's historical first eight values in logical row-major order, as float32."""
    import torch

    t = tensor.detach()
    if t.is_contiguous() or not t.numel():
        return t.reshape(-1)[:8].float()
    samples = []
    for flat in range(min(8, t.numel())):
        idx = []
        for dim in reversed(t.shape):
            flat, rem = divmod(flat, dim)
            idx.append(rem)
        samples.append(t[tuple(reversed(idx))])
    return torch.stack(samples).float()


def _byte_chunks(tensor, limit):
    import torch

    if not tensor.numel():
        return
    if tensor.is_contiguous() or tensor.numel() * tensor.element_size() <= limit:
        raw = tensor.contiguous().reshape(-1).view(torch.uint8)
        for offset in range(0, raw.numel(), limit):
            yield raw[offset : offset + limit].cpu().numpy()
    else:
        for index in range(tensor.shape[0]):
            yield from _byte_chunks(tensor[index], limit)


def state_sha256(model, chunk_bytes, *, include_nonpersistent=False):
    """Hash named parameters and persistent buffers, stored bits and sharing/layout.

    Optional runtime buffers include state omitted from checkpoint serialization.
    State dictionaries contain tensor references. Only the current byte chunk crosses
    to the host. Even non-contiguous matrices avoid a full-size materialization.
    """
    import torch

    if type(chunk_bytes) is not int or chunk_bytes <= 0:
        raise ValueError("fingerprint_chunk_bytes must be a positive integer")
    h = hashlib.sha256(b"atlas.torch_state/1\0")
    aliases = {}
    state = model.state_dict()
    if include_nonpersistent:
        for name, buffer in model.named_buffers(remove_duplicate=False):
            state.setdefault(name, buffer)
    for name in sorted(state):
        value = state[name]
        if (
            not torch.is_tensor(value)
            or value.is_meta
            or value.layout != torch.strided
            or value.is_quantized
            or value.is_conj()
            or value.is_neg()
        ):
            raise NotImplementedError(f"needs_backend: cannot fingerprint the stored bits of {name}")
        t = value.detach()
        storage = (str(t.device), t.untyped_storage().data_ptr())
        first = aliases.setdefault(storage, name) if t.numel() else name
        meta = json.dumps(
            [name, str(t.dtype), list(t.shape), list(t.stride()), t.storage_offset(), first],
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")
        h.update(len(meta).to_bytes(8, "little"))
        h.update(meta)
        h.update((t.element_size() * t.numel()).to_bytes(8, "little"))
        for chunk in _byte_chunks(t, chunk_bytes):
            h.update(chunk)
    return "sha256:" + h.hexdigest()
