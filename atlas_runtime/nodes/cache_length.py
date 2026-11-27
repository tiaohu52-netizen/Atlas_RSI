"""Measure a cache's reported token count or the tensor extents that grow with a prefix."""
from collections.abc import Mapping
import operator

from ..cache_fields import cache_members


def _count(value):
    try:
        n = operator.index(value)
    except (TypeError, ValueError, RuntimeError, OverflowError):
        return None
    return n if not isinstance(value, bool) and n >= 0 else None


def reported_length(cache):
    getter = getattr(cache, "get_seq_length", None)
    if callable(getter):
        unavailable = (AttributeError, IndexError, KeyError, TypeError, ValueError, NotImplementedError)
        try:
            result = _count(getter())
        except unavailable:
            result = None
        if result is not None:
            return result
        # Some APIs report per-layer occupancy only. Ask the actual layer identifiers and require agreement.
        layers = getattr(cache, "layers", None)
        if layers is None:
            layers = getattr(cache, "key_cache", None)
        if isinstance(layers, Mapping):
            indices = layers.keys()
        else:
            indices = range(len(layers)) if hasattr(layers, "__len__") else ()
        counts = set()
        for index in indices:
            try:
                counts.add(_count(getter(index)))
            except unavailable:
                counts.add(None)
            if None in counts or len(counts) > 1:
                break
        if len(counts) == 1 and None not in counts:
            return counts.pop()
    if isinstance(cache, Mapping):
        for key in ("length", "len", "past_length"):
            result = _count(cache.get(key))
            if result is not None:
                return result
    return None


def cache_length(cache):
    """Single-state compatibility reader for declared counts and standard legacy BHSD K/V pairs."""
    import torch
    count = reported_length(cache)
    if count is not None or not isinstance(cache, (tuple, list)) or not cache:
        return count
    lengths = set()
    for layer in cache:
        if not isinstance(layer, (tuple, list)) or len(layer) < 2:
            return None
        key, value = layer[:2]
        if not all(torch.is_tensor(t) and t.ndim == 4 for t in (key, value)) or key.shape[:3] != value.shape[:3]:
            return None
        lengths.add(key.shape[2])
    return lengths.pop() if len(lengths) == 1 else None


def _shapes(cache, path=(), ancestors=frozenset()):
    import torch
    if torch.is_tensor(cache):
        yield path, tuple(cache.shape)
        return
    if cache is None or id(cache) in ancestors or isinstance(cache, torch.nn.Module):
        return
    fields = cache_members(cache)
    if fields is None:
        return
    for name, value in fields.items():
        yield from _shapes(value, (*path, name), ancestors | {id(cache)})


class CacheLengthObservation:
    """Observe supplied positions across two real calls. Static capacity cannot identify occupancy."""
    def __init__(self):
        self.processed = 0
        self.shapes = {}
        self.previous = self.length = self.source = None
        self.axes = {}

    def observe(self, cache, appended):
        before = self.processed
        self.processed += appended
        self.previous, self.length = self.length, reported_length(cache)
        if self.length is not None:
            self.shapes, self.axes = {}, {}
            self.source = "cache_reported"
            return self.length
        shapes = dict(_shapes(cache))
        axes = {}
        for path, shape in shapes.items():
            old = self.shapes.get(path)
            if old is None or len(old) != len(shape):
                continue
            for axis, (a, b) in enumerate(zip(old, shape)):
                if a == before and b - a == appended:
                    axes[path, axis] = (a, b)
        self.shapes = shapes
        # Once witnesses exist, require their continued growth. A rolling window can reach capacity.
        if self.axes:
            axes = {key: pair for key, pair in axes.items() if key in self.axes}
        self.axes = axes
        self.source = None
        if axes:
            self.previous, self.length = next(iter(axes.values()))
            self.source = "observed_tensor_growth"
        return self.length

    def growth_witnesses(self):
        return [{"path": [k if isinstance(k, (str, int)) else repr(k) for k in path], "axis": axis,
                 "before": before, "after": after} for (path, axis), (before, after) in self.axes.items()]
