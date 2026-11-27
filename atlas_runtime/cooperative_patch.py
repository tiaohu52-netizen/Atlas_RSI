"""Byte-exact persistence of an adopted program on a strongly identified base state."""

from __future__ import annotations

import base64
import binascii
import sys


from .contract.generated import schema_id
from .contract.formats import worker_protocol_format
from .cooperative_lineage import digest
from .cooperative_regions import Replacement, resolve_rectangles, transaction
from .cooperative_study import fields, integer, items
from .parameter_edit import _digest


SCHEMA = schema_id("cooperative_patch")
RECTANGLE = ("id", "parameter", "rows", "cols")
BLOCK = (*RECTANGLE, "dtype", "before_digest", "after_digest", "data")


def _sha(value):
    if (
        not isinstance(value, str)
        or len(value) != 71
        or not value.startswith("sha256:")
        or any(c not in "0123456789abcdef" for c in value[7:])
    ):
        raise ValueError("expected a full lowercase sha256 digest")
    return value


def next_chain(parent, edits):
    # The chain identifies resulting stored bytes, independent of session handles and token count.
    keys = ("parameter", "rows", "cols", "flat_range", "dtype", "before_digest", "after_digest")
    writes = [{k: e[k] for k in keys if k in e} for e in edits]
    return digest({"schema": worker_protocol_format("weight_chain"), "parent": parent, "writes": writes})


def _strong(live):
    if live.weight_digest_kind != "torch_state_sha256":
        raise ValueError("durable patches require open.fingerprint_chunk_bytes on the initial model")
    if sys.byteorder != "little":
        raise NotImplementedError("needs_backend: little-endian tensor patch codec")
    return _sha(live.base_model_digest)


def export_patch(live, proposal, patches, following):
    import torch

    base = _strong(live)
    blocks = []
    for p in patches:
        data = p.after.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy()
        entry = p.receipt()
        block = {k: entry[k] for k in BLOCK if k != "data"}
        block["data"] = base64.b64encode(data).decode("ascii")
        blocks.append(block)
    patch = {
        "schema": SCHEMA,
        "base_model_digest": base,
        "parent_chain": _sha(live.weight_chain),
        "child_chain": _sha(following),
        "proposal": _sha(proposal),
        "blocks": blocks,
    }
    patch["id"] = digest(patch)
    return patch


def restore_patch(live, patch, max_bytes):
    import torch

    base = _strong(live)
    limit = integer(max_bytes, 1, "max_bytes")
    if live.finished:
        raise ValueError("generation is finished")
    fields(
        patch,
        ("schema", "id", "base_model_digest", "parent_chain", "child_chain", "proposal", "blocks"),
        "patch",
    )
    if (
        patch["schema"] != SCHEMA
        or patch["base_model_digest"] != base
        or patch["parent_chain"] != live.weight_chain
    ):
        raise ValueError("patch belongs to another base or parent weight chain")
    for key in ("id", "proposal", "child_chain"):
        _sha(patch[key])
    blocks = items(patch["blocks"], "patch.blocks")
    specs = []
    for b in blocks:
        fields(b, BLOCK, "patch block")
        _sha(b["before_digest"])
        _sha(b["after_digest"])
        specs.append({key: b[key] for key in RECTANGLE})
    regions = resolve_rectangles(live.model, specs, limit)
    total = 0
    for b in blocks:
        view = regions[b["id"]].view
        size = view.numel() * view.element_size()
        total += size
        if (
            total > limit
            or str(view.dtype) != b["dtype"]
            or not isinstance(b["data"], str)
            or len(b["data"]) != 4 * ((size + 2) // 3)
        ):
            raise ValueError("patch byte budget, dtype or encoded size mismatch")
    if digest({k: v for k, v in patch.items() if k != "id"}) != patch["id"]:
        raise ValueError("patch content digest mismatch")
    updates = []
    for b in blocks:
        r = regions[b["id"]]
        try:
            raw = bytearray(base64.b64decode(b["data"], validate=True))
        except (binascii.Error, ValueError) as exc:
            raise ValueError("invalid patch base64") from exc
        if len(raw) != r.view.numel() * r.view.element_size():
            raise ValueError("decoded patch length mismatch")
        after = torch.frombuffer(raw, dtype=r.view.dtype).reshape(r.view.shape)
        if not torch.isfinite(after).all().item() or _digest(after) != b["after_digest"]:
            raise ValueError("invalid or mismatched stored patch values")
        updates.append(Replacement(r, b["before_digest"], after, b["after_digest"]))
    receipts = [p.receipt() for p in updates]
    following = next_chain(live.weight_chain, receipts)
    if following != patch["child_chain"]:
        raise ValueError("patch child lineage digest mismatch")
    result = {
        "effective_position": live.position,
        "edits": receipts,
        "restored_proposal": patch["proposal"],
        "restored_patch": patch["id"],
    }
    # All allocations/validation precede the write; transaction verifies and restores on failure.
    previous = live._past, live._cooperative_pending, live.revision, live.weight_chain
    with transaction(updates, commit=True):
        try:
            live._past = None
            live._cooperative_pending = None
            live.revision = previous[2] + 1
            live.weight_chain = following
        except BaseException:
            live._past, live._cooperative_pending, live.revision, live.weight_chain = previous
            raise
    return result
