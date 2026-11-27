"""Unified HookBus tests across PyTorch nn.Module, fictional specimens, RoleHooks, and LiveGeneration."""
from __future__ import annotations

import torch
import torch.nn as nn

from atlas_runtime import adapters
from atlas_runtime.hooks import HookBus, model_hooks
from atlas_runtime.live_generation import LiveGeneration
from atlas_runtime.probes.base import RoleHooks


def test_hook_bus_intervenes_and_cleans_up_on_both_torch_and_specimen() -> None:
    # 1. Fictional MicroTransformerSpecimen via adapters.load("specimen:micro")
    loaded = adapters.load("specimen:micro", seed=17)
    base_logits = loaded.forward([1, 2])["logits"]

    bus = HookBus()
    events = []
    with bus.scoped() as scope:
        scope.register("pre_step", lambda ctx: events.append(("pre_step", ctx.state["pos"])))
        scope.register(
            "post_forward",
            lambda ctx: [0.0 for _ in ctx.output],
            target="blocks.0.attn",
            role="attn",
            name="zero_attn",
        )
        with model_hooks(loaded.model, bus, loaded.manifest):
            ablated_logits = loaded.forward([1, 2])["logits"]
            assert bus.stats()["total_hits"] >= 4
    assert ablated_logits != base_logits
    assert not bus.has_hooks()
    # After exit, model runs unhooked and reproduces baseline logits bit-for-bit
    assert loaded.forward([1, 2])["logits"] == base_logits

    # 2. PyTorch nn.Module via the exact same HookBus API
    torch_mod = nn.Sequential(nn.Linear(4, 4, bias=False), nn.ReLU())
    with torch.no_grad():
        torch_mod[0].weight.copy_(torch.eye(4))
    x = torch.tensor([[1.0, 2.0, -3.0, 4.0]])
    t_bus = HookBus()
    t_bus.register("post_forward", lambda ctx: ctx.output * 2.0, target="0")
    with model_hooks(torch_mod, t_bus):
        y = torch_mod(x)
    assert torch.allclose(y, torch.tensor([[2.0, 4.0, 0.0, 8.0]]))
    assert not torch_mod[0]._forward_hooks


def test_role_hooks_and_live_hooks_work_uniformly_on_specimen() -> None:
    loaded = adapters.load("specimen:micro", seed=9)
    rh = RoleHooks(loaded.model)
    seen = []
    count = rh.forward_by_role("attn", lambda target, args, out: seen.append(target), loaded.roles["attn"])
    assert count == len(loaded.roles["attn"])
    loaded.forward([0, 1])
    assert len(seen) == 2 * count
    rh.remove()
    assert loaded.model.specimen._hook_bus is None

    live = LiveGeneration("hook-sess", "specimen:micro", loaded, "cpu", [0, 1], None, True)
    probe_hits = []
    edit_hits = []
    live.hooks.register("on_probe", lambda ctx: probe_hits.append(ctx.target))
    live.hooks.register("on_edit", lambda ctx: edit_hits.append(ctx.target))
    from atlas_runtime.parameter_edit import ParameterEditSpec
    from atlas_runtime.live_probes import run_live_probe
    live.edit([ParameterEditSpec(parameter="blocks.0.w_o", op="scale", value=1.1)], 1024)
    assert edit_hits == ["blocks.0.w_o"]
    run_live_probe(
        live,
        {
            "action": "leace_audit",
            "module_name": "blocks.0.attn",
            "input_ids_batch": [[0, 1], [1, 2], [2, 3], [3, 4]],
            "Z": [[1.0], [0.0], [1.0], [0.0]],
        },
    )
    assert probe_hits == ["leace_audit"]
