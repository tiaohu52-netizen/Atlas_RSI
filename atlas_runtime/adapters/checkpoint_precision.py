"""Recover per-tensor precision when a generic HF loader chose a single floating dtype."""
import json
from pathlib import Path


def preserve_local_precision(model, directory, *, variant=None):
    from safetensors import safe_open
    import torch

    root = Path(directory)
    if not root.is_dir() or getattr(model, "is_quantized", False):
        return None
    suffix = "." + variant if variant else ""
    index = root / ("model.safetensors.index" + suffix + ".json")
    if index.is_file():
        wm = json.loads(index.read_bytes())["weight_map"]
        files = sorted({root/v for v in wm.values()})
    else:
        files = [root / ("model" + suffix + ".safetensors")]
    if not all(f.is_file() for f in files):
        return None
    state = model.state_dict(keep_vars=True)
    expected, by_object = {}, {}
    storage_dtypes = {}
    for file in files:
        with safe_open(str(file), framework="pt") as source:
            for k in source.keys():
                if index.is_file() and wm.get(k) != file.relative_to(root).as_posix():
                    continue
                spec = source.get_slice(k)
                expected[k] = (file, spec.get_dtype(), tuple(spec.get_shape()))
                if spec.get_dtype().startswith(("F", "BF")) and spec.get_dtype() not in storage_dtypes:
                    # A zero-row slice asks the installed safetensors backend for the actual Torch dtype.
                    scalar = not spec.get_shape()
                    storage_dtypes[spec.get_dtype()] = (source.get_tensor(k) if scalar else spec[:0]).dtype
    floating = {dt for _, dt, _ in expected.values() if dt.startswith(("F", "BF"))}
    if len(floating) < 2 and not any(k in state and dt in floating and state[k].dtype != storage_dtypes[dt]
                                     for k, (_, dt, _) in expected.items()):
        return None
    for name, tensor in state.items():
        if name in expected and tensor.is_floating_point():
            by_object.setdefault(id(tensor), []).append((name, tensor))
    work = {file: [] for file in files}
    for bindings in by_object.values():
        name, tensor = bindings[0]
        file, dtype, shape = expected[name]
        if any(expected[k][1:] != (dtype, shape) for k, _ in bindings):
            raise ValueError(f"incompatible stored dtypes or shapes for shared tensor {name}")
        if tuple(tensor.shape) != shape:
            raise ValueError(f"cannot preserve stored precision of {name} on a different shape")
        work[file].append((name, tensor, bindings))
    changed = []
    with torch.no_grad():
        for file, items in work.items():
            with safe_open(str(file), framework="pt") as source:
                for name, tensor, bindings in items:
                    value = source.get_tensor(name)
                    for alias, _ in bindings[1:]:
                        with safe_open(str(expected[alias][0]), framework="pt") as other:
                            if not torch.equal(value, other.get_tensor(alias)):
                                raise ValueError(f"conflicting stored values for tied tensors {name} and {alias}")
                    if value.dtype != tensor.dtype:
                        tensor.data = value.to(device=tensor.device, copy=True)
                        changed.append(name)
                        continue
                    tensor.copy_(value)
    unmatched = sorted(k for k, (_, dt, _) in expected.items() if dt in floating and k not in state)
    return dict(stored_floating_dtypes=sorted(floating), restored_dtypes=changed,
                unmatched_floating_tensors=unmatched)
