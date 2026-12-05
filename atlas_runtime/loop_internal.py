"""Measure and differentiate hidden states at actual repeated decoder boundaries."""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
import math

import torch

from .cooperative_measure import frozen_parameters
from .cooperative_vjp import affine_vjp, weight_tangent
from .research_regions import screen_objectives


class _BoundaryReached(Exception):
    """Stop a normal decoder forward as soon as the requested physical visit returns."""


class Boundary:
    def __init__(self, model, device):
        from .loop_layout import loop_frame

        self.model, self.device = model, device
        self.text, _, raw = loop_frame(model)
        first, end, visits = (raw["loop_settings"][k] for k in ("start", "end", "eval_count"))
        self.last = self.text.layers[end - 1]
        self.allowed = {m for i in range(first, end) for m in self.text.layers[i].modules()}
        self.physical_layers = {
            m: i for i in range(first, end) for m in self.text.layers[i].modules()
        }
        self.frame = {"first_layer": first, "last_layer": end - 1, "visits": visits}
        self.forwards = self.backwards = 0

    def states(self, ids, visit):
        found = []

        def capture(module, args, value):
            if not torch.is_tensor(value) or value.ndim != 3 or value.shape[:2] != (1, len(ids)):
                raise ValueError("loop exit is not a single token-aligned hidden-state matrix")
            found.append(value[0])
            if len(found) == visit:
                raise _BoundaryReached

        hook = self.last.register_forward_hook(capture)
        try:
            self.forwards += 1
            self.text(
                input_ids=torch.tensor([ids], dtype=torch.long, device=self.device), use_cache=False
            )
        except _BoundaryReached:
            return found
        finally:
            hook.remove()
        raise ValueError("decoder returned before the required loop visit")

    def counted(self):
        self.backwards += 1


@dataclass
class Reference:
    id: str
    ids: tuple
    teacher: torch.Tensor
    gap: torch.Tensor
    position_gaps: tuple = ()

    def distance(self, hidden):
        return (hidden.float() - self.teacher).square().sum() / self.gap


@torch.no_grad()
def references(boundary, contexts):
    result = []
    for c in contexts:
        states = boundary.states(c["ids"], boundary.frame["visits"])
        teacher = states[-1].detach().float().clone()
        gap = (states[0].float() - teacher).square().sum()
        if not torch.isfinite(gap).item() or gap.item() <= 0:
            raise ValueError(f"{c['id']}: no finite, nonzero first-to-final reference gap")
        by_position = (states[0].float() - teacher).square().sum(-1)
        position_gaps = tuple(part.sum().item() for part in by_position.tensor_split(3))
        result.append(Reference(c["id"], c["ids"], teacher, gap, position_gaps))
    return result


def summarize(examples):
    return {
        "first_gap": math.fsum(v["first_gap"] for v in examples.values()) / len(examples),
        "final_drift": math.fsum(v["final_drift"] for v in examples.values()) / len(examples),
        "max_final_drift": max(v["final_drift"] for v in examples.values()),
        "examples": examples,
    }


@torch.no_grad()
def readings(boundary, refs, *, positions=False):
    rows = {}
    for ref in refs:
        states = boundary.states(ref.ids, boundary.frame["visits"])
        pair = [ref.distance(states[i]).item() for i in (0, -1)]
        if not all(math.isfinite(v) for v in pair):
            raise ValueError("nonfinite hidden-state response")
        rows[ref.id] = {"first_gap": pair[0], "final_drift": pair[1]}
        if positions:
            left = (states[0].float() - ref.teacher).square().sum(-1)
            right = (states[-1].float() - ref.teacher).square().sum(-1)
            rows[ref.id]["positions"] = [
                {"first_gap": a.sum().item() / den, "final_drift": b.sum().item() / den}
                if den > 0
                else None
                for a, b, den in zip(left.tensor_split(3), right.tensor_split(3), ref.position_gaps)
            ]
    return summarize(rows)


def locate(boundary, refs, limit):
    def loss(ids, ref):
        return ref.distance(boundary.states(ids, 1)[0]) / len(refs)

    return screen_objectives(
        boundary.model, {r.ids: r for r in refs}, loss, limit, boundary.counted, boundary.allowed
    )


def gradients(boundary, refs, regions, *, final_exit=False):
    gradients = {k: torch.zeros_like(r.view, dtype=torch.float32) for k, r in regions.items()}
    visits = {"fit_region_vjp_calls": 0}
    with torch.enable_grad(), frozen_parameters(boundary.model), ExitStack() as stack:
        variables = {k: weight_tangent(r) for k, r in regions.items()}
        for k, r in regions.items():
            hook = r.module.register_forward_hook(
                affine_vjp([r], [variables[k]], visits), prepend=True
            )
            stack.callback(hook.remove)
        for ref in refs:
            visits_to_read = boundary.frame["visits"] if final_exit else 1
            value = ref.distance(boundary.states(ref.ids, visits_to_read)[-1]) / len(refs)
            partials = torch.autograd.grad(value, list(variables.values()), allow_unused=False)
            boundary.counted()
            for k, g in zip(variables, partials):
                gradients[k].add_(g.detach().float())
    return gradients
