"""Static CUDA graph inputs and private copies of an initialized virtual recurrent cache slot."""

from copy import deepcopy
from collections.abc import Mapping

import torch
from torch.utils._pytree import tree_flatten, tree_unflatten

from .cache_fields import cache_members


class GraphUnsupported(Exception):
    """An invocation does not have the measured fixed, single-token execution semantics."""


def tensor_layout(t):
    return tuple(t.shape), tuple(t.stride()), t.dtype, t.device


def recurrent_slot(view, *, check_fields=False):
    layers = getattr(view, "layers", None)
    physical = getattr(layers, "physical", None)
    if physical is None or not hasattr(view, "cache"):
        raise GraphUnsupported("no physical-to-virtual recurrent cache view")
    slot = layers[physical]
    if getattr(slot, "record_past", True) or not view.has_previous_state(physical, state_idx=0):
        raise GraphUnsupported("recurrent cache is recording history or not initialized")
    state = []
    for name in ("conv_states", "recurrent_states"):
        values = getattr(slot, name, None)
        if (
            not isinstance(values, (tuple, list, Mapping))
            or len(values) != 1
            or isinstance(values, Mapping)
            and 0 not in values
            or not torch.is_tensor(values[0])
        ):
            raise GraphUnsupported("expected one initialized convolution and recurrence state")
        state.append(values[0])
    (d1, p1, n1), (d2, p2, n2) = [
        (t.device, t.untyped_storage().data_ptr(), t.untyped_storage().nbytes()) for t in state
    ]
    if d1 == d2 and max(p1, p2) < min(p1 + n1, p2 + n2):
        raise GraphUnsupported("overlapping recurrent cache storage needs a shared capture binding")
    if check_fields:
        _metadata(view, slot)
    return slot, tuple(state)


def _metadata(view, slot):
    """The two-state recording can freeze Python metadata. Other tensor operands need their own binding."""
    mutable = set()
    def read(v, path, ancestors):
        if v is None or isinstance(v, (bool, int, str, bytes, float, complex, torch.dtype, torch.device, type)):
            return type(v), v
        if type(v) in (list, tuple, dict, torch.Size) and id(v) not in ancestors:
            if type(v) in (dict, list):
                mutable.add(id(v))
            if type(v) is dict and any(type(k) not in (bool, int, str) for k in v):
                raise GraphUnsupported(f"unbound cache metadata keys at {path}")
            children = v.items() if type(v) is dict else enumerate(v)
            return type(v), tuple((k, read(child, f"{path}[{k!r}]", ancestors | {id(v)})) for k, child in children)
        raise GraphUnsupported(f"unbound cache field {path} requires a capture binding for {type(v).__name__}")

    signature = []
    for name, obj, bound in (("slot", slot, ("conv_states", "recurrent_states")),
                             ("owner", view.cache, ("layers",)), ("view", view, ("cache", "layers")),
                             ("layer view", view.layers, ("cache", "physical", "virtual"))):
        fields = cache_members(obj)
        if fields is None:
            raise GraphUnsupported(f"needs_backend: inspectable {name} state before capture")
        signature.append((type(obj), {k:read(v, f"{name}.{k}", set())
                                      for k, v in fields.items() if k not in bound}))
    return signature, mutable


class PrivateCache:
    def __init__(self, view):
        slot, tensors = recurrent_slot(view)
        self.layout = tuple(tensor_layout(t) for t in tensors)
        self.metadata, original_containers = _metadata(view, slot)
        self.buffers = tuple(t.detach().clone(memory_format=torch.preserve_format) for t in tensors)
        try:
            private = deepcopy(slot, {id(t): b for t, b in zip(tensors, self.buffers, strict=True)})
            owner = deepcopy(view.cache, {id(view.cache.layers): [private]})
        except (TypeError, ValueError, RuntimeError) as exc:
            raise GraphUnsupported(f"cannot isolate recurrent cache state: {exc}") from exc
        if private is slot or owner is view.cache:
            raise GraphUnsupported("cache copy retained the original owner or slot")
        self.view = type(view)(owner, view.layers.physical, 0)
        self.slot_class = type(slot)
        if original_containers.intersection(self._check_private()):
            raise GraphUnsupported("private cache retained mutable parent metadata")

    def _check_private(self):
        slot, tensors = recurrent_slot(self.view)
        metadata, containers = _metadata(self.view, slot)
        if metadata != self.metadata or any(t is not b for t, b in zip(tensors, self.buffers, strict=True)):
            raise GraphUnsupported("private cache metadata or tensor binding changed during execution")
        return containers

    def inputs(self, view):
        slot, actual = recurrent_slot(view)
        if (
            type(slot) is not self.slot_class
            or tuple(tensor_layout(t) for t in actual) != self.layout
            or _metadata(view, slot)[0] != self.metadata
        ):
            raise GraphUnsupported("recurrent cache physical layout or metadata changed")
        self._check_private()
        return actual

    def read(self, actual):
        for dst, src in zip(self.buffers, actual, strict=True):
            dst.copy_(src)

    def write(self, actual):
        self._check_private()
        for dst, src in zip(actual, self.buffers, strict=True):
            dst.copy_(src)


class Inputs:
    def __init__(self, args, kwargs, cache_arg):
        values = dict(kwargs)
        cache = values.pop(cache_arg) if cache_arg else None
        self.cache_arg = cache_arg
        self.cache = PrivateCache(cache) if cache is not None else None
        flat, self.spec = tree_flatten((args, values))
        self.static = []
        self.layout = []
        for v in flat:
            if torch.is_tensor(v):
                if not v.is_cuda or v.requires_grad and torch.is_grad_enabled():
                    raise GraphUnsupported("expected inference tensors on CUDA")
                self.static.append(v.detach().clone(memory_format=torch.preserve_format))
                self.layout.append(tensor_layout(v))
            elif v is None or type(v) in (bool, str, int, float):
                self.static.append(v)
                self.layout.append(None)
            else:
                raise GraphUnsupported("dynamic non-tensor argument " + type(v).__name__)
        self.args, self.kwargs = tree_unflatten(self.static, self.spec)
        if self.cache is not None:
            self.kwargs[cache_arg] = self.cache.view

    def load(self, args, kwargs):
        values = dict(kwargs)
        actual = self.cache.inputs(values.pop(self.cache_arg)) if self.cache is not None else None
        flat, spec = tree_flatten((args, values))
        if spec != self.spec:
            raise GraphUnsupported("call structure differs from the captured forward")
        for v, dst, layout in zip(flat, self.static, self.layout, strict=True):
            if layout is None:
                if type(v) is not type(dst) or v != dst:
                    raise GraphUnsupported("non-tensor execution argument changed")
            elif not torch.is_tensor(v) or tensor_layout(v) != layout:
                raise GraphUnsupported("tensor layout differs from the captured forward")
        for v, dst, layout in zip(flat, self.static, self.layout, strict=True):
            if layout is not None:
                dst.copy_(v)
        if actual is not None:
            self.cache.read(actual)
        return actual

    def result(self, actual, output):
        new = output.clone() if torch.is_tensor(output) else tuple(v.clone() for v in output)
        if actual is not None:
            self.cache.write(actual)
        return new
