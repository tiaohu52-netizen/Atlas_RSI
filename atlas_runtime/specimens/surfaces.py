"""Model-owned or inferred controlled inputs and numeric readouts for active experiments."""

import hashlib
import inspect
import json
import random
from bisect import bisect_left
from collections.abc import Mapping

import torch

from .active import InputsUnavailable, Surface
from .input_trees import bind_inputs, variation as _variation
from .readouts import allocate, output_reader


def _function(model):
    for name in ("forward", "readout"):
        candidate = getattr(model, name, None)
        if callable(candidate):
            return name, candidate
    if callable(model):
        return "call", model
    raise InputsUnavailable("needs_backend: callable forward, readout or experiment surface")


def _signature(model):
    _, function = _function(model)
    schema = getattr(function, "schema", None)
    if schema is not None:
        return [arg.name for arg in schema.arguments if arg.name != "self"]
    return list(inspect.signature(function).parameters)


def _input_pair(model, options):
    provided = options.get("inputs")
    if provided is not None:
        if not isinstance(provided, list) or len(provided) != 2 or not all(isinstance(x, dict) for x in provided):
            raise ValueError("inputs needs two mappings from argument names to numeric values")
        return provided[0], provided[1], "supplied inputs"
    names = _signature(model)
    bundled = getattr(model, "get_all_bundled_inputs", None)
    if callable(bundled):
        examples = bundled()
        if examples:
            first = dict(zip(names, examples[0]))
            second = (dict(zip(names, examples[1])) if len(examples) > 1 else
                      {k: _variation(v) for k, v in first.items()})
            return first, second, "bundled forward examples"
    dummy = getattr(model, "dummy_inputs", None)
    from .declared_inputs import examples as declared_examples
    declared = declared_examples(model, names, options)
    if isinstance(dummy, Mapping) and dummy and set(dummy) <= set(names) and set(dummy) != {"input_ids"}:
        if not (set(_required_names(model)) - dummy.keys()) and (declared is None or declared[0].keys() <= dummy.keys()):
            return dict(dummy), _variation(dummy), "model example inputs"
    if declared is not None and not (set(_required_names(model)) - declared[0].keys()):
        return declared
    if "input_ids" in names and not (set(_required_names(model)) - {"input_ids"}):
        vocab = getattr(model, "vocab_size", None) or getattr(getattr(model, "config", None), "vocab_size", None)
        embeddings = getattr(model, "get_input_embeddings", None)
        if not vocab and callable(embeddings):
            vocab = getattr(embeddings(), "num_embeddings", None)
        if type(vocab) is int and vocab > 0:
            rng = random.Random(options.get("seed", 0))
            width = options.get("positions", 4)
            if type(width) is not int or width < 1:
                raise ValueError("positions must be a positive integer")
            bound = getattr(getattr(model, "config", None), "max_position_embeddings", None)
            width = min(width, bound) if type(bound) is int and bound > 0 else width
            a = [rng.randrange(vocab) for _ in range(width)]
            b = [(v + rng.randrange(1, vocab)) % vocab for v in a] if vocab > 1 else a
            batch = isinstance(model, torch.nn.Module)
            return {"input_ids": [a] if batch else a}, {"input_ids": [b] if batch else b}, "model vocabulary"
    if isinstance(dummy, Mapping) and dummy and set(dummy) <= set(names) and not (set(_required_names(model)) - dummy.keys()):
        return dict(dummy), _variation(dummy), "model example inputs"
    if isinstance(model, torch.nn.Linear):
        x = model.weight.new_zeros((1, model.in_features))
        return {"input": x}, {"input": torch.ones_like(x)}, "linear input width"
    raise InputsUnavailable(f"needs_backend: two input examples or an experiment surface for forward{tuple(names)}")


def _required_names(model):
    _, fn = _function(model)
    schema = getattr(fn, "schema", None)
    if schema is not None:
        return [a.name for a in schema.arguments if a.name != "self" and not a.has_default_value()]
    return [a.name for a in inspect.signature(fn).parameters.values()
            if a.default is inspect.Parameter.empty and a.kind in (a.POSITIONAL_ONLY, a.POSITIONAL_OR_KEYWORD, a.KEYWORD_ONLY)]


def _describe(t):
    out = dict(shape=list(t.shape), dtype=str(t.dtype))
    if t.numel() <= 128:
        out["values"] = t.detach().cpu().tolist()
    else:
        from ..model_identity import _byte_chunks
        digest = hashlib.sha256()
        for chunk in _byte_chunks(t.detach(), 4 * 1024 * 1024):
            digest.update(chunk)
        out["sha256"] = digest.hexdigest()
    return out


def _coords(tensors, changes, limit, seed):
    """Sample differing coordinates by rank without allocating a Python object per pixel."""
    chunks = []
    total = 0
    for k, tensor in tensors.items():
        a, b = tensor.view(-1), changes[k].view(-1)
        for start in range(0, a.numel(), 65536):
            count = int((a[start:start+65536] != b[start:start+65536]).sum().item())
            if count:
                chunks.append((k, start, total, total+count))
                total += count
    sizes = {k: 0 for k in tensors}
    for k, _, lo, hi in chunks:
        sizes[k] += hi-lo
    rng = random.Random(seed)
    ranks, offset = [], 0
    for size, count in zip(sizes.values(), allocate(list(sizes.values()), limit)):
        ranks.extend(offset+i for i in sorted(rng.sample(range(size), count)))
        offset += size
    coords = {}
    for k, start, lo, hi in chunks:
        selected = ranks[bisect_left(ranks, lo):bisect_left(ranks, hi)]
        if selected:
            a = tensors[k].view(-1)[start:start+65536]
            b = changes[k].view(-1)[start:start+65536]
            positions = (a != b).nonzero().flatten()
            for offset in positions[[i-lo for i in selected]].tolist():
                i = start + offset
                coords[f"{k}[{i}]"] = (k, i)
    return coords, total


def discover(loaded, options, device, axis_budget=5, pair=None, internal=False):
    model = loaded.model
    saved_inputs = getattr(loaded, "meta", {}).get("experiment_inputs")
    if pair is None and "inputs" not in options and saved_inputs is not None:
        pair = saved_inputs(options) if callable(saved_inputs) else saved_inputs
    base, other, source = pair if pair is not None else _input_pair(model, options)
    tensors, changes, paths, constants, materialize = bind_inputs(
        base, other, device, preserve_scalars=source not in ("supplied inputs", "model vocabulary"))
    axes_limit = options.get("max_axes", axis_budget)
    if type(axes_limit) is not int or axes_limit < 1:
        raise ValueError("max_axes must be positive")
    coords, count_axes = _coords(tensors, changes, axes_limit, options.get("seed", 0))
    limit = options.get("max_readouts", 16)
    if type(limit) is not int or limit < 1:
        raise ValueError("max_readouts must be positive")
    selection = {}
    reset = getattr(model, "reset", None)
    as_torch = isinstance(model, torch.nn.Module)
    operation, function = _function(model)
    calls = 0
    reference = dict(source=source, operation=operation, reset=callable(reset), inputs={k: _describe(v) for k, v in tensors.items()},
                     alternatives={k: _describe(v) for k, v in changes.items()})
    for k, path in paths.items():
        reference["inputs"][k]["path"] = path
    if constants:
        reference["constant_inputs"] = constants
    boundary = None
    if internal or options.get("module_path") is not None:
        from .module_readout import ModuleReadout
        boundary = ModuleReadout(model, options.get("module_path"), options.get("module_visit", 1),
                                 options.get("max_modules", max(1, 2*axis_budget)))
        reference["module"] = boundary.description

    def physical(name, amount):
        k, i = coords[name]
        a, b = tensors[k].view(-1)[i], changes[k].view(-1)[i]
        if amount == 0:
            return a
        if amount == 1:
            return b
        if a.is_floating_point() and 0 < amount < 1:
            return torch.lerp(a.double(), b.double(), amount).to(a.dtype)
        raise ValueError(f"invalid level {amount!r} for {name}")

    @torch.inference_mode()
    def observe_levels(levels):
        if callable(reset):
            reset()
        args = {k: v.clone() for k, v in tensors.items()}
        for name, amount in levels.items():
            k, i = coords[name]
            if amount == 0:
                continue
            args[k].view(-1)[i] = physical(name, amount)
        bound = materialize(args if as_torch or getattr(loaded, "meta", {}).get("tensor_inputs") else
                            {k: v.tolist() for k, v in args.items()})
        def read(raw):
            if targets is not None:
                from .token_targets import token_readings
                raw = token_readings(raw, bound, targets)
            return project(raw)
        if boundary is not None:
            return boundary.observe(execute, bound, read)
        return read(execute(**bound))

    def execute(**args):
        nonlocal calls
        calls += 1
        call = getattr(loaded, "meta", {}).get("experiment_call") or (model if as_torch else function)
        return call(**args)

    project = output_reader(options, limit, selection)
    targets = options.get("token_targets")
    if targets is not None:
        if not isinstance(targets, list) or not targets:
            raise ValueError("token_targets needs at least one output/input binding")
        reference["token_targets"] = targets

    continuous = tuple(a for a, (k, _) in coords.items() if tensors[k].is_floating_point())
    positions = {k: i for i, k in enumerate(tensors)}
    frame = json.dumps([operation if boundary is None else "module", [(list(t.shape), str(t.dtype))
                       for t in tensors.values()]], separators=(",", ":"))
    alternative = None
    if as_torch and boundary is None and not isinstance(model, torch.jit.ScriptModule):
        alternative = lambda: discover(loaded, options, device, axis_budget, (base, other, source), internal=True)
    return Surface(tuple(coords), lambda active: observe_levels(dict.fromkeys(active, 1)), reference, selection,
                   (lambda: calls) if operation in ("forward", "call") else None,
                   continuous, observe_levels if continuous else None, frame,
                   {a: f"{positions[k]}/{i}" for a, (k, i) in coords.items()}, count_axes,
                   lambda levels: tuple(physical(a, levels.get(a, 0)).item() for a in coords), alternative)
