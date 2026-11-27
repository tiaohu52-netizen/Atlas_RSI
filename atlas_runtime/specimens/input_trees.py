"""Separate perturbable coordinates from the argument structure expected by a model."""
import json
from collections.abc import Mapping

import torch


def variation(value):
    if isinstance(value, Mapping):
        return {k: variation(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        parts = [variation(v) for v in value]
        return type(value)(*parts) if hasattr(value, "_fields") else type(value)(parts)
    if not torch.is_tensor(value):
        return value
    if value.dtype == torch.bool:
        return ~value
    if value.is_floating_point() or value.is_complex():
        return torch.where(value == 0, torch.ones_like(value), torch.zeros_like(value))
    # Preserve the observed alphabet when a single saved example is available.
    return value.flatten().roll(1).reshape(value.shape)


def _container(v):
    return isinstance(v, Mapping) or isinstance(v, tuple) or (
        isinstance(v, list) and any(isinstance(x, (Mapping, torch.Tensor)) for x in v))


def bind_inputs(base, other, device, *, preserve_scalars):
    tensors, changes, paths, constants = {}, {}, {}, {}
    def walk(a, b, path):
        name = str(path[0]) + "".join("[" + json.dumps(x, ensure_ascii=False) + "]" for x in path[1:])
        if _container(a) or (preserve_scalars and isinstance(a, list)):
            if isinstance(a, Mapping):
                if not isinstance(b, Mapping) or a.keys() != b.keys():
                    raise ValueError(f"input mapping differs at {path}")
                children = {k: walk(v, b[k], (*path, k)) for k, v in a.items()}
                return lambda values: {k: fn(values) for k, fn in children.items()}
            if type(b) is not type(a) or len(a) != len(b):
                raise ValueError(f"input sequence differs at {path}")
            parts = [walk(v, b[i], (*path, i)) for i, v in enumerate(a)]
            if hasattr(a, "_fields"):
                return lambda values: type(a)(*(fn(values) for fn in parts))
            return lambda values: type(a)(fn(values) for fn in parts)
        if isinstance(a, (str, bytes)) or a is None:
            if type(a) is not type(b) or a != b:
                raise ValueError(f"changing a nonnumeric argument at {path} needs an observation surface")
            constants[name] = repr(a)
            return lambda values: a
        if name in tensors:
            raise ValueError(f"ambiguous input path {path}")
        first = torch.as_tensor(a, device=device).contiguous()
        second = torch.as_tensor(b, device=device).contiguous()
        if first.shape != second.shape or first.dtype != second.dtype:
            raise ValueError(f"input shape or dtype differs at {path}")
        tensors[name], changes[name], paths[name] = first, second, list(path)
        if preserve_scalars and type(a) in (bool, int, float, complex):
            return lambda values: values[name].item() if torch.is_tensor(values[name]) else values[name]
        return lambda values: values[name]
    if base.keys() != other.keys():
        raise ValueError("the two input examples have different arguments")
    bindings = {k: walk(v, other[k], (k,)) for k, v in base.items()}
    def materialize(values):
        return {k: fn(values) for k, fn in bindings.items()}
    return tensors, changes, paths, constants, materialize
