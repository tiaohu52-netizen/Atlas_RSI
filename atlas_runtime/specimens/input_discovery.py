"""Construct forward inputs from types and dimensions, revising them after a rejected call."""

import inspect
import math
import re

import torch

from .graph_inputs import graph_inputs
from .input_trees import variation


def _arguments(model):
    schema = getattr(model.forward, "schema", None)
    if schema is not None:
        required = [a for a in schema.arguments if a.name != "self" and not a.has_default_value()]
        return [a.name for a in required] if all(a.type.kind() == "TensorType" for a in required) else []
    signature = inspect.signature(model.forward)
    return [name for name, arg in signature.parameters.items()
            if arg.default is inspect.Parameter.empty and arg.kind in
            (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)]


def _shapes(model):
    """Try exact graph types first; parameter widths are proposals for the runtime to check."""
    graph = getattr(model.forward, "graph", None)
    if graph is not None:
        types = [v.type() for v in graph.inputs() if v.type().kind() == "TensorType"]
        sizes = [t.sizes() for t in types]
        if sizes and all(s is not None and all(isinstance(n, int) and n > 0 for n in s) for s in sizes):
            yield tuple(tuple(s) for s in sizes)
    widths = []
    for p in model.parameters():
        if p.ndim == 2 and p.shape[1] > 0 and p.shape[1] not in widths:
            widths.append(p.shape[1])
    for size in widths:
        yield ((1, size),)
    yield ((1,),)
    yield ((1, 1),)
    for size in widths:
        yield ((size,),)
    yield ((),)


def _correct_shape(message, shapes):
    # PyTorch reports which actual tensor dimension rejected an index. This
    # correction is only a proposal; a fresh call must still accept it.
    match = re.search(r"index (-?\d+) (?:is )?out of (?:bounds|range) for dimension (\d+) with size (\d+)", message)
    if len(shapes) != 1:
        return None
    shape = list(shapes[0])
    if match:
        index, dim, actual = map(int, match.groups())
    else:
        select = re.search(r"index (-?\d+) out of range for tensor of size \[([\d, ]+)\] at dimension (\d+)", message)
        if not select:
            return None
        index, dims, dim = select.groups()
        index, dim = int(index), int(dim)
        sizes = [int(n.strip()) for n in dims.split(",")]
        if sizes != shape or not 0 <= dim < len(sizes):
            return None
        actual = sizes[dim]
    if not 0 <= dim < len(shape) or shape[dim] != actual:
        return None
    shape[dim] = max(index+1, -index)
    return (tuple(shape),)


def find_inputs(model, device, budget, max_elements):
    if not isinstance(model, torch.nn.Module):
        return None, []
    names = _arguments(model)
    if not names:
        return None, []
    if type(max_elements) is not int or max_elements < 1:
        raise ValueError("max_input_elements must be positive")
    floating = next((p.dtype for p in model.parameters() if p.is_floating_point()), torch.float32)
    candidates = []
    try:
        typed = graph_inputs(model, names)
    except (RuntimeError, ValueError, AttributeError, TypeError, IndexError):
        typed = None
    if typed:
        candidates.append((tuple(s for s, _ in typed), tuple(t for _, t in typed), "input consumers in the graph"))
    for proposal in _shapes(model):
        shapes = proposal * len(names) if len(proposal) == 1 else proposal
        if len(shapes) == len(names):
            candidates.extend((shapes, (dtype,)*len(names), "forward type or dimensions") for dtype in (floating, torch.long))
    seen, attempts = set(), []
    while candidates and len(attempts) < budget:
        shapes, dtypes, reason = candidates.pop(0)
        if (shapes, dtypes) in seen or sum(math.prod(s) for s in shapes) > max_elements:
            continue
        seen.add((shapes, dtypes))
        args = {name: torch.zeros(shape, device=device, dtype=dt) for name, shape, dt in zip(names, shapes, dtypes)}
        entry = dict(shapes={name: list(t.shape) for name, t in args.items()},
                     dtypes={name: str(t.dtype) for name, t in args.items()}, reason=reason)
        if len(set(dtypes)) == 1:
            entry["dtype"] = str(dtypes[0])
        attempts.append(entry)
        try:
            with torch.inference_mode():
                reset = getattr(model, "reset", None)
                if callable(reset):
                    reset()
                entry["forward_started"] = True
                model(**args)
        except (RuntimeError, TypeError, ValueError, IndexError) as exc:
            lines = [line.strip() for line in str(exc).splitlines() if line.strip()]
            error = lines[-1][:500] if lines else type(exc).__name__
            entry["error"] = error
            corrected = _correct_shape(error, shapes)
            if corrected:
                candidates.insert(0, (corrected, dtypes, "prior index error"))
            continue
        entry["accepted"] = True
        alternatives = {name: (variation(t) if t.is_floating_point() else torch.ones_like(t))
                        for name, t in args.items()}
        return (args, alternatives, "accepted runtime input probe"), attempts
    return None, attempts
