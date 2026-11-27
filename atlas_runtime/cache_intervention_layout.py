"""Observe cache tensors and fork a returned cache while preserving its native container."""

from collections.abc import Mapping
from copy import deepcopy

import torch


def _field(obj, name):
    return obj.get(name) if isinstance(obj, Mapping) else getattr(obj, name, None)


def cache_tensors(cache):
    """Yield (layer, role, tensor) for layer objects, legacy pairs, or parallel K/V lists."""
    layers = _field(cache, "layers")
    if layers is None:
        keys, values = _field(cache, "key_cache"), _field(cache, "value_cache")
        if keys is not None and values is not None:
            layers = zip(keys, values, strict=True)
        elif isinstance(cache, (list, tuple)):
            layers = cache
        else:
            raise NotImplementedError("needs_backend: supply a layout for this returned cache container")
    indexed = layers.items() if isinstance(layers, Mapping) else enumerate(layers)
    for layer, state in indexed:
        if isinstance(state, (list, tuple)):
            if len(state) != 2:
                raise NotImplementedError("needs_backend: supply the KV slots for this multi-state layer")
            keys, values = state
        else:
            keys, values = _field(state, "keys"), _field(state, "values")
        for kind, tensor in (("key", keys), ("value", values)):
            if tensor is not None:
                if not torch.is_tensor(tensor):
                    raise NotImplementedError(f"needs_backend: supply a tensor layout for {layer!r} {kind}")
                if tensor.numel():
                    yield layer, kind, tensor


def observe(layout, cache):
    slots = {}
    for layer, kind, tensor in layout(cache):
        key = layer, kind
        if key in slots:
            raise ValueError(f"repeated cache slot {key!r}")
        if not torch.is_tensor(tensor) or tensor.is_meta or tensor.layout != torch.strided or not tensor.numel():
            raise NotImplementedError(f"needs_backend: materialized strided cache tensor for {key!r}")
        slots[key] = tensor
    if not slots:
        raise NotImplementedError("needs_backend: no materialized KV tensor observed at this prefix")
    return slots


def fork_cache(cache, slots, replacements):
    """Copy metadata and tensors. Only explicitly replaced slots change their numerical values."""
    by_object = {}
    for key, tensor in slots.items():
        prior = by_object.setdefault(id(tensor), key)
        if prior != key and (key in replacements or prior in replacements):
            raise NotImplementedError("needs_backend: supply a fork adapter to edit aliased cache slots")
    memo = {id(slots[key]): tensor.clone() for key, tensor in replacements.items()}
    try:
        return deepcopy(cache, memo)
    except (RuntimeError, TypeError) as err:
        raise NotImplementedError("needs_backend: supply a fork adapter for this cache's native state") from err


def isolated(cache, layout, slots, replacements, fork):
    result = fork(cache, slots, replacements)
    cloned = observe(layout, result)
    if cloned.keys() != slots.keys():
        raise ValueError("fork changed the set of observed cache slots")
    shared = {(t.device, t.untyped_storage().data_ptr()) for t in slots.values()}
    shared.update((t.device, t.untyped_storage().data_ptr()) for t in replacements.values())
    for key, actual in cloned.items():
        expected = replacements.get(key, slots[key])
        if (actual.device, actual.untyped_storage().data_ptr()) in shared:
            raise ValueError(f"fork shares native tensor storage with the source at {key!r}")
        if (actual.shape != expected.shape or actual.dtype != expected.dtype
                or actual.device != expected.device or not torch.equal(actual, expected)):
            raise ValueError(f"fork changed values or failed to apply the replacement at {key!r}")
    return result
