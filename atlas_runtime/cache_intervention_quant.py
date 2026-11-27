"""Packed cache interventions on declared tensor axes, independent of a decoder architecture."""

import torch

from .group_quant import decode, encode
from .specimens.quantized_readout import pack_codes, unpack_codes


def axis_index(axis, rank):
    if type(axis) is not int or not -rank <= axis < rank:
        raise ValueError(f"axis {axis!r} is outside a rank-{rank} cache tensor")
    return axis % rank


def symmetric_grid(values, rule):
    """Hard decode a packed symmetric grid. The selected axis can be time, features, or another axis."""
    unknown = set(rule) - {"axis", "bits", "group", "layer", "kind", "heads", "head_axis"}
    if unknown:
        raise ValueError(f"unrecognized symmetric cache grid options: {sorted(unknown)}")
    axis = axis_index(rule["axis"], values.ndim)
    bits, group = rule["bits"], rule.get("group")
    arranged = values.movedim(axis, -1)
    matrix = arranged.reshape(-1, arranged.shape[-1])
    codes, scales = encode(matrix, bits, group)
    packed = pack_codes(codes, bits)
    restored = unpack_codes(packed, bits, matrix.shape).to(values.device)
    restored = decode(restored, scales, group).reshape(arranged.shape).movedim(-1, axis)
    return restored.to(values.dtype), {"codes": packed, "scales": scales}


def _head_selection(rule, value):
    if "heads" not in rule:
        if "head_axis" in rule:
            raise ValueError("head_axis requires explicit heads")
        return None, None
    if "head_axis" not in rule:
        raise ValueError("heads require the physical head_axis of this cache layout")
    axis = axis_index(rule["head_axis"], value.ndim)
    heads = rule["heads"]
    if (not isinstance(heads, (list, tuple)) or not heads or
            any(type(h) is not int or not 0 <= h < value.shape[axis] for h in heads) or
            len(set(heads)) != len(heads)):
        raise ValueError("heads must be distinct valid indices of the declared axis")
    return axis, heads


def prepare_intervention(slots, rules, codec=symmetric_grid):
    """Return distinct dense replacements and actual tensor payload sizes for the selected prefix."""
    original = sum(t.numel() * t.element_size() for t in slots.values())
    replacements, pieces, selections = {}, [], {}
    unchanged, encoded = original, 0
    for rule in rules:
        layers = rule.get("layer")
        if layers is not None and not isinstance(layers, (list, tuple)):
            layers = [layers]
        targets = [k for k in slots if (layers is None or k[0] in layers) and
                   ("kind" not in rule or rule["kind"] == k[1])]
        if not targets or (layers is not None and not set(layers).issubset(k[0] for k in targets)):
            raise ValueError(f"cache intervention target is absent from the observed slots: {rule!r}")
        for key in targets:
            source = slots[key]
            axis, heads = _head_selection(rule, source)
            if key in selections:
                previous_axis, used = selections[key]
                if heads is None or previous_axis != axis or not used.isdisjoint(heads):
                    raise ValueError(f"overlapping edits to cache slot {key!r}")
                used.update(heads)
            else:
                selections[key] = axis, set(heads or ())
            indices = torch.tensor(heads, device=source.device) if heads is not None else None
            subset = source.index_select(axis, indices) if heads is not None else source
            restored, payload = codec(subset.clone(), rule)
            if (restored.shape != subset.shape or restored.dtype != source.dtype or
                    restored.device != source.device or not torch.isfinite(restored).all()):
                raise ValueError(f"cache codec returned incompatible values for {key!r}")
            if not payload or any(not torch.is_tensor(t) for t in payload.values()):
                raise ValueError("cache codec must expose its actual stored tensor payloads")
            if heads is None:
                replacements[key] = restored
            else:
                if key not in replacements:
                    replacements[key] = source.clone()
                replacements[key].index_copy_(axis, indices, restored)
            sizes = {name: t.numel() * t.element_size() for name, t in payload.items()}
            original_part = subset.numel() * subset.element_size()
            unchanged -= original_part
            encoded += sum(sizes.values())
            piece = dict(layer=key[0], kind=key[1], head_axis=axis, heads=heads, bytes=sizes,
                         original=original_part, changed_elements=int((restored != subset).sum()))
            if codec is symmetric_grid:
                piece.update(grid="symmetric_signed_absmax", bits=rule["bits"], axis=rule["axis"],
                             group=rule.get("group"))
            pieces.append(piece)
    return replacements, dict(original=original, payload=unchanged + encoded, unedited=unchanged,
                              encoded=encoded, pieces=pieces,
                              scope="observed prefix KV tensor payload, with forwards on decoded native tensors")
