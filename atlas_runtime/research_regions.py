"""Locate writable rectangles using activations and adjoints from the actual fit examples."""
from __future__ import annotations

from contextlib import ExitStack
import math

from .cooperative_measure import frozen_parameters, weighted_edges
from .cooperative_regions import _storage


def _affines(model):
    import torch
    owners = {}
    for iterator in (model.named_parameters, model.named_buffers):
        for path, param in iterator(remove_duplicate=False):
            owners.setdefault(_storage(param), []).append(path)
    for name, module in model.named_modules():
        if type(module) is not torch.nn.Linear or "forward" in module.__dict__:
            continue
        param = module.weight
        path = name + ".weight" if name else "weight"
        if (type(param) is torch.nn.Parameter and param.is_contiguous() and param.is_floating_point()
                and not param.is_meta and owners.get(_storage(param)) == [path]):
            yield path, module


def _best_window(energy, width):
    import numpy as np
    sums = np.add.reduceat(energy, np.arange(0, len(energy), width), dtype=np.float64)
    index = int(np.argmax(sums))
    return [index * width, min((index + 1) * width, len(energy))], float(sums[index])


def rectangles(path, rows, columns, limit):
    """For aligned tiles, ||G_rows||F ||X_cols||F bounds ||G_rows^T X_cols||F."""
    tiles = []
    height = 1
    heights = []
    while height < min(len(rows), limit):
        heights.append(height)
        height *= 2
    for height in [*heights, min(len(rows), limit)]:
        width = min(len(columns), limit // height)
        r, y = _best_window(rows, height)
        c, x = _best_window(columns, width)
        score = math.sqrt(y) * math.sqrt(x)
        if not math.isfinite(score):
            raise ValueError(f"nonfinite gradient bound at {path}")
        tiles.append({"region": {"id": path, "parameter": path, "rows": r, "cols": c}, "bound": score})
    return sorted(tiles, key=lambda t: -t["bound"])


def screen(meter, cases, mixture, limit):
    import torch
    edges = weighted_edges(cases, mixture)

    def loss(prefix, weights):
        meter.study.check("max_backwards", meter.counters["backwards"] + 1)
        tokens = sorted(weights)
        scores = meter.predict(prefix, tokens)
        return -torch.dot(scores, scores.new_tensor([weights[t] for t in tokens]))

    def counted():
        meter.counters["backwards"] += 1

    return screen_objectives(meter.live.model, edges, loss, limit, counted)


def screen_objectives(model, inputs, loss, limit, counted, allowed=None):
    """Rank physical weight rectangles by observed adjoints of a supplied scalar objective."""
    import torch
    modules = {path: m for path, m in _affines(model) if allowed is None or m in allowed}
    if not modules:
        return [], {"eligible_affines": 0, "visited": []}
    totals, masks = {}, {}
    visits = {}
    repeat_cosines = {}
    seeds = []
    previous = {}

    def install(path):
        def hook(module, args, out):
            x = args[0] if args else None
            if (not torch.is_tensor(x) or x.ndim not in (2, 3) or x.shape[-2] != len(prefix)
                    or x.shape[:-1] != out.shape[:-1] or (x.ndim == 3 and x.shape[0] != 1)):
                return
            x = x.detach()
            v = x.reshape(-1, x.shape[-1])[-1].float()
            if path in previous:
                a = previous[path]
                norms = a.norm() * v.norm()
                cosine = (a @ v) / norms.clamp_min(torch.finfo(v.dtype).tiny)
                repeat_cosines.setdefault(path, []).append(torch.where(norms > 0, cosine, torch.nan))
            previous[path] = v.clone()
            visits[path] = visits.get(path, 0) + 1
            if not out.requires_grad:
                out = out.detach().requires_grad_(True)
                seeds.append(out)

            def backward(grad):
                with torch.no_grad():
                    gy = grad.detach().reshape(-1, grad.shape[-1]).float()
                    xx = x.reshape(-1, x.shape[-1]).float()
                    a, b = gy.square().sum(0), xx.square().sum(0)
                    if path not in totals:
                        totals[path] = (a, b)
                    else:
                        totals[path][0].add_(a)
                        totals[path][1].add_(b)
            out.register_hook(backward)
            return out
        return hook

    with torch.inference_mode(False), torch.enable_grad(), frozen_parameters(model), ExitStack() as stack:
        for path, module in modules.items():
            stack.callback(module.register_forward_hook(install(path)).remove)
        for prefix, value in inputs.items():
            previous.clear()
            seeds.clear()
            objective = loss(prefix, value)
            if not seeds or not objective.requires_grad:
                continue
            torch.autograd.grad(objective, seeds, allow_unused=True)
            counted()
            del objective
    seeds.clear()
    previous.clear()
    ranked = []
    for path, (y, x) in totals.items():
        tiles = rectangles(path, y.cpu().numpy(), x.cpu().numpy(), limit)
        if tiles[0]["bound"] > 0:
            ranked.append({**tiles[0], "alternatives": tiles[1:]})
    for path, values in repeat_cosines.items():
        finite = [v for v in torch.stack(values).cpu().tolist() if math.isfinite(v)]
        if finite:
            masks[path] = {"mean_input_cosine": math.fsum(finite) / len(finite), "pairs": len(finite)}
    ranked.sort(key=lambda r: (-r["bound"], r["region"]["parameter"]))
    return ranked, {"eligible_affines": len(modules), "fit_prefixes": len(inputs),
                    "invocations": visits, "repeated_inputs": masks,
                    "ranking": [{"region": r["region"], "bound": r["bound"]} for r in ranked]}
