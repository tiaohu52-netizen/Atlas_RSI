"""Program the residual streams handed from one visit of a physical loop to the next."""

import sys
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from functools import wraps

import torch

from .loop_operator_binding import bind_helper


class StreamHandoff(torch.nn.Module):
    """Three stored scalars control stream carry, signed mean shift and residual extrapolation."""

    def __init__(self, like, coefficients):
        super().__init__()
        self.coefficients = torch.nn.Parameter(like.new_tensor(coefficients), requires_grad=False)

    def forward(self, mean, entry, streams):
        carry, shift, relax = self.coefficients.float().unbind()
        center = mean.float()
        residual = streams.float()
        difference = (residual[..., 0, :] - residual[..., 1, :]) * 0.5
        shared = shift * difference + relax * (center - entry.float())
        value = torch.lerp(center.unsqueeze(-2), residual, carry) + shared.unsqueeze(-2)
        return value.to(mean.dtype)


def endpoints(text, first, last):
    provider = sys.modules[type(text).__module__]
    for layer, i in ((text.layers[first], first), (text.layers[last], last)):
        physical = getattr(layer, "_mhc_physical", None)
        settings = getattr(layer, "_mhc_settings", {})
        if physical != i or (
            settings.get("start"),
            settings.get("end"),
            settings.get("streams"),
        ) != (first, last + 1, 2):
            raise NotImplementedError(
                "needs_backend: the two residual-stream boundaries must coincide with the physical loop"
            )
    return provider


@contextmanager
def handoff(text, first, last, operator):
    provider = endpoints(text, first, last)
    enter, leave = provider.enter, provider.leave
    current = ContextVar("atlas_stream_handoff", default=None)
    calls = {"transfers": 0}

    def start(hidden, physical, settings):
        state = current.get()
        if state is None or state["count"] <= 1:
            return enter(hidden, physical, settings)
        state["visit"] += 1
        if state["pending"] is not None:
            value = operator(hidden, state["entry"], state["pending"])
            state["pending"] = None
            calls["transfers"] += 1
        else:
            value = enter(hidden, physical, settings)
        state["entry"] = hidden
        return value

    def finish(streams, physical, settings):
        state = current.get()
        if state is not None and 0 < state["visit"] < state["count"]:
            state["pending"] = streams
        return leave(streams, physical, settings)

    original = text.forward

    @wraps(original)
    def forward(*args, **kwargs):
        count = text._loop_plan.count(first)
        mark = current.set({"count": count, "visit": 0, "pending": None, "entry": None})
        try:
            return original(*args, **kwargs)
        finally:
            current.reset(mark)

    with ExitStack() as scope:
        a = scope.enter_context(bind_helper(text.layers[first], provider, "enter", start))
        z = scope.enter_context(bind_helper(text.layers[last], provider, "leave", finish))
        if (a, z) != (1, 1):
            raise NotImplementedError(
                "needs_backend: expected one entrance and one exit implementation"
            )
        if "forward" in vars(text):
            scope.callback(setattr, text, "forward", original)
        else:
            scope.callback(delattr, text, "forward")
        text.forward = forward
        yield calls


def install(text, config):
    """Construct a regular HF child module before the checkpoint loader restores its parameters."""
    if config["format"] != "atlas.stream_handoff/1":
        raise ValueError("unknown stream handoff")
    first, last = config["first_layer"], config["last_layer"]
    operator = StreamHandoff(text.embed_tokens.weight, [0.0, 0.0, 0.0])
    text.add_module("atlas_handoff", operator)
    scope = ExitStack()
    calls = scope.enter_context(handoff(text, first, last, operator))
    text._atlas_handoff_context = scope
    text._atlas_handoff_calls = calls
