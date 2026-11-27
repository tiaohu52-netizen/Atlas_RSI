"""Fingerprint reachable tensor values, storage sharing and inspectable state of a returned cache."""
import hashlib
import json
from collections import Counter
from collections.abc import Mapping
from types import SimpleNamespace

import torch

from .cache_fields import cache_members
from .model_identity import _byte_chunks


# These fields only determine historical digest ordering. Every other instance field is also visited.
_LEGACY_ORDER = ("keys", "values", "conv_states", "recurrent_states")


def _type(value):
    return type(value).__module__ + "." + type(value).__qualname__


def _encoded(value):
    return json.dumps(value, separators=(",", ":")).encode()


def _ordered(names):
    names = list(names)
    try:
        return sorted(names)
    except TypeError:
        return sorted(names, key=lambda name: (_type(name), _encoded(name)))


def cache_snapshot(cache, *, require_complete=False, chunk_bytes=4 * 1024 * 1024):
    """Hash observed state. Opaque native handles remain explicit and cannot certify an equality trial."""
    if cache is None:
        raise NotImplementedError("needs_backend: a returned cache state")
    if type(chunk_bytes) is not int or chunk_bytes < 1:
        raise ValueError("chunk_bytes must be a positive byte budget")
    h, meta = hashlib.sha256(), hashlib.sha256()
    counts, sizes = Counter(), Counter()
    storage_groups, tensor_objects, container_paths = {}, {}, {}
    unobserved = []
    storage_ranges = {}

    def note(*record):
        meta.update(_encoded(record))

    def missing(path, value, reason):
        entry = dict(path=path, type=_type(value), reason=reason)
        unobserved.append(entry)
        note("unobserved", entry)

    def tensor(value, path, layer, slot_type, field, subpath):
        if value.is_meta or value.layout != torch.strided or value.is_nested:
            missing(path, value, "requires a materialized tensor layout")
            return
        value_id = tensor_objects.setdefault(id(value), len(tensor_objects))
        storage = value.untyped_storage()
        size = storage.nbytes()
        start = storage.data_ptr()
        key = (value.device, start, size) if size else (value.device, storage)
        if key not in storage_groups:
            storage_groups[key] = len(storage_groups)
            if size:
                storage_ranges.setdefault(value.device, []).append((start, start+size, storage_groups[key]))
        note("tensor", path, value_id, storage_groups[key], size, value.storage_offset(),
             list(value.stride()), str(value.device), value.is_conj(), value.is_neg())
        index = subpath[0] if len(subpath) == 1 else (subpath or 0)
        h.update(_encoded((layer, slot_type, field, index, str(value.dtype), list(value.shape))))
        payload = value.detach()
        if value.is_quantized:
            scheme = str(value.qscheme())
            if value.qscheme() in (torch.per_tensor_affine, torch.per_tensor_symmetric):
                calibration = [scheme, value.q_scale().hex(), value.q_zero_point()]
            else:
                calibration = [scheme, value.q_per_channel_axis(), value.q_per_channel_scales().tolist(),
                               value.q_per_channel_zero_points().tolist()]
            h.update(_encoded(calibration))
            payload = value.int_repr()
        for raw in _byte_chunks(payload.resolve_conj().resolve_neg(), chunk_bytes):
            h.update(raw)
        sizes[str(field)] += payload.nbytes
        counts[str(field)] += 1

    def visit(value, path, layer, slot_type, field=None, subpath=()):
        if torch.is_tensor(value):
            tensor(value, path, layer, slot_type, "state" if field is None else field, subpath)
            return
        if value is None or isinstance(value, (str, int, bool, bytes, float, torch.dtype, torch.device, type)):
            if isinstance(value, type):
                literal = value.__module__ + "." + value.__qualname__
            elif isinstance(value, (bytes, float)):
                literal = value.hex()
            else:
                literal = str(value)
            note("scalar", path, _type(value), literal)
            return
        fields = cache_members(value)
        # Some cache providers expose their public slot through a property backed by a private field.
        if layer is not None and field is None and not isinstance(value, (Mapping, tuple, list)):
            opaque = fields is None
            fields = {} if opaque else fields
            for name in _LEGACY_ORDER:
                if name not in fields:
                    extra = getattr(value, name, None)
                    if extra is not None:
                        fields[name] = extra
            if opaque and fields:
                missing(path, value, "only named public tensor properties are exposed by this slot")
        if fields is None:
            missing(path, value, "provide an inspectable cache state for this native or callable field")
            return
        if not fields and not isinstance(value, (Mapping, tuple, list, SimpleNamespace)):
            missing(path, value, "object exposes no instance fields; a native payload may be inaccessible")
            return
        if id(value) in container_paths:
            note("reference", path, container_paths[id(value)])
            return
        container_paths[id(value)] = path
        note("container", path, _type(value))
        if any(not isinstance(k, (str, int)) for k in fields):
            missing(path, value, "provide stable string or integer keys for this mapping")
            return
        ordered = [k for k in _LEGACY_ORDER if k in fields] + _ordered(k for k in fields if k not in _LEGACY_ORDER)
        for name in ordered:
            visit(fields[name], [*path, name], layer, slot_type, name if field is None else field,
                  () if field is None else (*subpath, name))

    declared = getattr(cache, "atlas_cache_state", None)
    state = declared() if callable(declared) else cache
    scope = "model-declared cache state" if callable(declared) else "reachable instance fields and tensor storage"
    roots = cache_members(state)
    if isinstance(state, (tuple, list)):
        layers, roots = state, {}
    elif roots is not None:
        layers = roots.pop("layers", None)
        if layers is None and not isinstance(state, Mapping):
            layers = getattr(state, "layers", None)
    else:
        layers = None
    note("cache", _type(cache), scope)
    if layers is None:
        visit(state, [], None, type(state).__name__)
        layer_count = None
    else:
        if isinstance(layers, (str, bytes)) or not hasattr(layers, "__len__"):
            raise NotImplementedError("needs_backend: a repeatably enumerable cache layer collection or atlas_cache_state()")
        slots = list(layers.items()) if isinstance(layers, Mapping) else list(enumerate(layers))
        if any(not isinstance(k, (str, int)) for k, _ in slots):
            raise NotImplementedError("needs_backend: stable string or integer layer identifiers")
        container_paths[id(state)] = []
        container_paths[id(layers)] = ["layers"]
        for i, slot in sorted(slots, key=lambda pair: (_type(pair[0]), pair[0])):
            visit(slot, ["layers", i], i, type(slot).__name__)
        layer_count = len(slots)
        if roots:
            if any(not isinstance(k, (str, int)) for k in roots):
                missing([], state, "provide stable string or integer root keys")
            else:
                for name in _ordered(roots):
                    visit(roots[name], [name], None, type(state).__name__, name)
    if require_complete and unobserved:
        raise NotImplementedError(f"needs_backend: incomplete cache-state comparison at {unobserved[0]['path']!r}")
    unique_bytes = 0
    overlap_groups = []
    for ranges in storage_ranges.values():
        right = 0
        for left, end, identity in sorted(ranges):
            if left >= right:
                base = left
                group = []
                overlap_groups.append(group)
            group.append((identity, left - base))
            unique_bytes += max(0, end - max(left, right))
            right = max(right, end)
    for group in sorted(sorted(g) for g in overlap_groups if len(g) > 1):
        note("overlapping_storage_ranges", group)
    return dict(sha256=h.hexdigest(), virtual_layers=layer_count, tensors=dict(counts), bytes=dict(sizes),
                metadata_sha256=meta.hexdigest(), unique_storage_bytes=unique_bytes, scope=scope, unobserved=unobserved)
