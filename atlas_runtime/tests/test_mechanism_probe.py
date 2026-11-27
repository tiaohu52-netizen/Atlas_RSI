"""Synthetic copy-mechanism ground truth for the ML5 probe."""
from __future__ import annotations

import torch

from atlas_runtime import api, synth


def test_copy_model_uses_the_head_and_not_the_mlp():
    model = synth.copy_toy()
    ids = torch.tensor([[1, 1, 1, 1, 1, 1]])
    baseline = model(input_ids=ids).logits.argmax(-1).tolist()[0]
    assert baseline == [1] * 6

    head = model.model.layers[0].self_attn.o_proj
    handle = head.register_forward_pre_hook(lambda module, inputs: (inputs[0] * 0,))
    try:
        ablated = model(input_ids=ids).logits.argmax(-1).tolist()[0]
    finally:
        handle.remove()
    assert ablated == [2] * 6

    mlp = model.model.layers[0].mlp
    handle = mlp.register_forward_hook(lambda module, inputs, output: output * 0)
    try:
        control = model(input_ids=ids).logits.argmax(-1).tolist()[0]
    finally:
        handle.remove()
    assert control == baseline


def test_copy_geometry_exposes_one_head():
    doc = api.geometry("synth:copy")
    assert len(doc["layers"]) == 1
    attention = doc["layers"][0]["attention"]
    assert attention["n_heads"] == 1
    assert attention["head_dim"] == 16
    assert attention["o_proj"] == "model.layers.0.self_attn.o_proj"
