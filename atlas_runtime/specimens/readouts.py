"""Choose coordinates across the outputs of one forward and keep their identities stable."""
from collections.abc import Mapping
import dataclasses
import hashlib

import torch


def spread(size, count):
    return [i * (size-1) // max(1, count-1) for i in range(count)]


def allocate(capacities, limit):
    if sum(capacities) <= limit:
        return list(capacities)
    lo, hi = 0, min(max(capacities),limit)+1
    while hi-lo > 1:
        middle = (hi+lo)//2
        if sum(min(cap,middle) for cap in capacities) <= limit:
            lo = middle
        else:
            hi = middle
    counts = [min(cap,lo) for cap in capacities]
    active = [i for i, cap in enumerate(capacities) if cap>lo]
    for i in spread(len(active),limit-sum(counts)):
        counts[active[i]] += 1
    return counts


def _take(value, indices):
    if value.is_contiguous():
        return value.view(-1)[indices]
    # Use only the selected coordinates even when logical flattening would copy the entire activation.
    coords, stride = [], 1
    for size in reversed(value.shape):
        coords.append([(index//stride) % size for index in indices])
        stride *= size
    return value[tuple(reversed(coords))]


def child(value, key):
    if isinstance(value, Mapping) or isinstance(key, int):
        return value[key]
    return getattr(value, key)


def leaves(value, path=(), ancestors=frozenset()):
    if value is None:
        return
    if isinstance(value, (str, bytes, torch.Tensor)):
        yield path, value
        return
    if id(value) in ancestors:
        return
    if isinstance(value, Mapping):
        members = value.items()
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        members = ((f.name, getattr(value, f.name)) for f in dataclasses.fields(value))
    elif isinstance(value, tuple) and hasattr(value, "_fields"):
        members = zip(value._fields, value)
    elif isinstance(value, tuple) or (isinstance(value, list) and any(
            isinstance(x, (Mapping, torch.Tensor)) for x in value)):
        members = enumerate(value)
    else:
        try:
            t = torch.as_tensor(value)
        except (TypeError, ValueError, RuntimeError):
            if isinstance(value, list):
                members = enumerate(value)
            elif hasattr(value, "__dict__"):
                members = ((k, v) for k, v in vars(value).items() if not k.startswith("_"))
            elif hasattr(value, "logits"):
                members = [("logits", value.logits)]
            else:
                return
        else:
            yield path, t
            return
    for key, item in members:
        yield from leaves(item, (*path, key), ancestors | {id(value)})


def _observables(raw, paths):
    seen = set()
    for path in paths:
        part = raw
        for key in path:
            part = child(part, key)
        for key, value in leaves(part, tuple(path)):
            if key not in seen and (not isinstance(value, torch.Tensor) or value.numel()):
                seen.add(key)
                yield key, value


def output_reader(options, limit, description):
    requested = options.get("output_paths")
    if requested is not None and ("output_path" in options or not isinstance(requested, list)
                                   or not requested or any(not isinstance(p, list) for p in requested)):
        raise ValueError("supply one output_path or a nonempty list of output_paths")
    paths = requested if requested is not None else [options.get("output_path", [])]
    symbols = {}
    def read(raw):
        items = list(_observables(raw, paths))
        if not items:
            raise ValueError("no readable output at the selected paths")
        if description:
            order = {tuple(e["path"]):i for i,e in enumerate(description["leaves"])}
            items.sort(key=lambda item: order.get(item[0],len(order)))
        entries, arrays, capacities = [], [], []
        for path, value in items:
            entry = dict(path=list(path))
            if isinstance(value, (str, bytes)):
                digest = hashlib.sha256(value.encode() if isinstance(value, str) else value).hexdigest()
                ref = symbols.setdefault(path, digest)
                entry.update(symbol_type=type(value).__name__, reference_sha256=ref,
                             quantity="equality with the first observed symbol")
                flat = torch.tensor([float(ref == digest)])
            else:
                entry.update(shape=list(value.shape), dtype=str(value.dtype))
                value = value.dequantize() if value.is_quantized else value
                legacy_last = "output_path" in options and path and path[-1] == "logits"
                last = bool(options.get("last_position", legacy_last)) and value.ndim >= 2
                entry["last_position"] = last
                if last:
                    value = value[(-1,)*(value.ndim-1)]
                if value.is_complex():
                    entry["representation"] = "real_imaginary_pairs"
                    value = torch.view_as_real(value.resolve_conj())
                flat = value
            entries.append(entry)
            arrays.append(flat)
            capacities.append(flat.numel())
        counts = allocate(capacities, limit)
        chosen = options.get("readout_indices")
        if chosen is not None and (len(items) != 1 or not isinstance(chosen, list) or not chosen
                                   or any(type(i) is not int or not 0 <= i < capacities[0] for i in chosen)):
            raise ValueError("readout_indices must refer to one selected output")
        vector = []
        for entry, flat, count in zip(entries, arrays, counts):
            indices = chosen if chosen is not None else spread(flat.numel(), count)
            entry.update(indices=indices, offset=len(vector))
            if indices:
                vector.extend(_take(flat, indices).detach().double().cpu().tolist())
        current = dict(leaves=entries, width=len(vector))
        if len(entries) == 1:
            current.update(entries[0])
        if description and description != current:
            raise ValueError("model returned a different output layout")
        description.update(current)
        return vector
    return read


def saved_projection(description, options, width):
    """Select original output paths and indices from the saved, possibly sparse measurement."""
    if not any(key in options for key in ("output_path", "output_paths", "readout_indices", "max_readouts")):
        return description, None
    leaves = description.get("leaves")
    if leaves is None:
        if "indices" in description:
            leaves = [dict(description, offset=0)]
        else:
            leaves = [dict(description, path=[], indices=list(range(width)), offset=0, scope="stored vector")]
    paths = options.get("output_paths", [options.get("output_path", [])])
    if not isinstance(paths, list) or not paths or any(not isinstance(p, list) for p in paths):
        raise ValueError("output paths must be a nonempty list of paths")
    if any(not any(e["path"][:len(p)] == p for e in leaves) for p in paths):
        raise ValueError("output path is absent from the saved specimen")
    entries = [e for e in leaves if any(e["path"][:len(p)] == p for p in paths)]
    counts = [len(e["indices"]) for e in entries]
    limit = options.get("max_readouts", sum(counts))
    if type(limit) is not int or limit < 1:
        raise ValueError("no saved measurements in the requested output scope")
    indices = options.get("readout_indices")
    if indices is not None and (len(entries) != 1 or not isinstance(indices, list) or not indices or
            any(type(i) is not int or i not in entries[0]["indices"] for i in indices)):
        raise ValueError("requested coordinate was not measured on this specimen")
    columns, selected = [], []
    for entry, total, quota in zip(entries, counts, allocate(counts, limit)):
        which = [entry["indices"].index(i) for i in indices] if indices is not None else spread(total,quota)
        selected.append(dict(entry, offset=len(columns), indices=[entry["indices"][i] for i in which]))
        columns.extend(entry["offset"] + i for i in which)
    if not columns:
        raise ValueError("no saved measurements in the requested output scope")
    result = dict(leaves=selected, width=len(columns))
    if len(selected) == 1:
        result.update(selected[0])
    return result, columns
