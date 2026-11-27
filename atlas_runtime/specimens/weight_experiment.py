"""A bounded experiment on stored coefficients when the full computation is unavailable."""

import json
import math
from pathlib import Path
import random

from .active import Surface
from ..weights import container_kind


def weight_surface(source, options, trials):
    if source is None or source.kind != "safetensors":
        return None
    from safetensors import safe_open

    path = Path(source.origin)
    if path.is_file():
        files = [path]
    else:
        index = path / "model.safetensors.index.json"
        if index.is_file():
            mapping = json.loads(index.read_bytes())["weight_map"]
            files = sorted({path / fn for fn in mapping.values() if (path / fn).is_file()})
        else:
            files = [f for f in sorted(path.iterdir()) if f.is_file() and container_kind(f) == "safetensors"]
    candidates = []
    for file in files:
        with safe_open(str(file), framework="pt") as data:
            for name in data.keys():
                shape = data.get_slice(name).get_shape()
                if all(n > 0 for n in shape):
                    candidates.append((math.prod(shape[-2:]), name, file, shape))
    max_axes = options.get("max_axes", max(1, trials.bit_length()))
    max_outputs = options.get("max_readouts", 16)
    if any(type(n) is not int or n < 1 for n in (max_axes, max_outputs)):
        raise ValueError("weight experiment needs positive max_axes and max_readouts")
    for _, name, file, shape in sorted(candidates, reverse=True):
        rows, cols = ([1, 1] + shape)[-2:]
        width = min(cols, max_axes)
        outputs = min(rows, max_outputs)
        start = random.Random(options.get("seed", 0)).randrange(cols - width + 1)
        selected = [i * (rows - 1) // max(1, outputs - 1) for i in range(outputs)]
        prefix = (slice(0, 1),) * max(0, len(shape)-2)
        with safe_open(str(file), framework="pt") as data:
            block = data.get_slice(name)
            def read_row(row):
                if not shape:
                    return data.get_tensor(name).reshape(1)
                col = slice(start, start+width)
                key = (*prefix, slice(row, row+1), col) if len(shape) > 1 else (col,)
                return block[key].reshape(-1)
            try:
                parts = [read_row(row) for row in selected]
                if any(t.is_complex() for t in parts):
                    continue
                weights = [t.double().tolist() for t in parts]
            except (NotImplementedError, RuntimeError):
                continue
        names = tuple(f"column[{i}]" for i in range(start, start + width))
        def observe(active):
            indices = [names.index(key) for key in active]
            return [math.fsum(row[i] for i in indices) for row in weights]
        return Surface(names, observe, dict(source="stored coefficients applied to binary inputs", file=str(file),
                       tensor=name, dtype=str(parts[0].dtype), shape=shape, prefix_indices=[0]*len(prefix),
                       columns=list(range(start, start + width))),
                       dict(rows=selected, operation="matrix-vector product"), lambda: 0)
    return None
