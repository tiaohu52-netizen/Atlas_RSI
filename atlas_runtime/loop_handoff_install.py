"""Specialize exact stream carry without introducing a parameter or changing an existing tensor."""

from contextlib import ExitStack

import torch

from .loop_handoff_core import handoff, install


class CarryStreams(torch.nn.Module):
    def forward(self, mean, entry, streams):
        return streams


def install_program(text, config):
    mode = config["mode"]
    if mode == "carry":
        op = CarryStreams()
        text.add_module("atlas_handoff", op)
        scope = ExitStack()
        text._atlas_handoff_calls = scope.enter_context(
            handoff(text, config["first_layer"], config["last_layer"], op)
        )
        text._atlas_handoff_context = scope
    elif mode == "coefficients":
        install(text, config)
    else:
        raise ValueError("unknown stream handoff specialization")
    text._atlas_handoff_program_id = config["id"]
