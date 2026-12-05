import pytest
import torch
from atlas_runtime.expert_schedule import scheduled_stack


class Affine(torch.nn.Module):
    layer_type = "test"

    def __init__(self, scale, shift):
        super().__init__()
        self.scale, self.shift = scale, shift

    def forward(self, hidden, **kwargs):
        return hidden * self.scale + self.shift


class Stack(torch.nn.Module):
    def __init__(self, scale, shift):
        super().__init__()
        self.layers = torch.nn.ModuleList([Affine(scale, shift)])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


def test_order_is_noncommutative_and_shell_restores():
    experts = {"A": Stack(2, 0), "B": Stack(1, 3)}
    original = experts['A'].layers
    for order, expected in [("AB", 5), ("BA", 8), ("AA", 4), ("BB", 7)]:
        seq = [{"expert": e, "module": "layers.0", "alpha": 1.0, "input_scale": 1.0} for e in order]
        with scheduled_stack(experts['A'], experts, "layers", seq, ["layer_type"]) as state:
            assert experts['A'](torch.tensor(1.)).item() == expected
            assert state['layer_calls'] == 2
        assert experts['A'].layers is original


def test_failed_source_resolution_does_not_change_shell():
    model = Stack(2, 0)
    original = model.layers
    with pytest.raises(AttributeError):
        with scheduled_stack(model, {"A": model}, "layers", [{"expert": "A", "module": "absent", "alpha": 1.0, "input_scale": 1.0}], []):
            pass
    assert model.layers is original


def test_fractional_step_and_exception_restore():
    model = Stack(1, 4)
    original = model.layers
    with pytest.raises(RuntimeError):
        with scheduled_stack(model, {"A": model}, "layers", [{"expert": "A", "module": "layers.0", "alpha": .25, "input_scale": 1.0}], []):
            assert model(torch.tensor(1.)).item() == 2
            raise RuntimeError("stop")
    assert model.layers is original


def test_cache_cannot_alias_virtual_depths():
    model = Stack(1, 4)
    with scheduled_stack(model, {"A": model}, "layers", [{"expert": "A", "module": "layers.0", "alpha": 1.0, "input_scale": 1.0}], []):
        with pytest.raises(ValueError, match="cache-free"):
            model.layers[0](torch.tensor(1.), past_key_values=object())


def test_trace_and_declared_bridge_follow_virtual_depth():
    model = Stack(1, 4)
    seq = [{"expert": "A", "module": "layers.0", "alpha": 1.0, "input_scale": 1.0},
           {"expert": "A", "module": "layers.0", "alpha": 1.0, "input_scale": .5}]
    with scheduled_stack(model, {"A": model}, "layers", seq, [],
                         {"indices": [0, 1], "positions": [-1]}) as state:
        result = model(torch.ones(1, 2, 3))
        assert torch.equal(result, torch.full_like(result, 6.5))
        assert state['trace']['1'][0]['before'] == [[2.5, 2.5, 2.5]]
        assert state['trace']['1'][0]['after'] == [[6.5, 6.5, 6.5]]


def test_bridge_step_and_round_conditioned_step_intervene():
    from atlas_runtime.bridges import build_bridge

    class SubLayer(torch.nn.Module):
        layer_type = "test"

        def __init__(self, scale, shift):
            super().__init__()
            self.proj = torch.nn.Linear(4, 4, bias=False)
            with torch.no_grad():
                self.proj.weight.copy_(torch.eye(4) * scale)
            self.shift = shift

        def forward(self, hidden, **kwargs):
            return self.proj(hidden) + self.shift

    class TwoLayerStack(torch.nn.Module):
        def __init__(self, scale, shift):
            super().__init__()
            self.layers = torch.nn.ModuleList([SubLayer(scale, shift)])

        def forward(self, x):
            for layer in self.layers:
                x = layer(x)
            return x

    model = TwoLayerStack(2.0, 1.0)
    bridge = build_bridge({
        "kind": "gated_moe_residual", "hidden_size": 4, "rank": 2, "num_experts": 2,
        "top_k": 2, "rms_eps": 1e-6, "activation": "silu", "init_mode": "zero",
        "init_scale": 0.02, "seed": 3,
    })
    x = torch.ones(1, 2, 4)
    # Round 0 -> zero-init bridge -> Round 1: must equal bridge-free 2*(2*1+1)+1 = 7
    seq = [
        {"expert": "A", "module": "layers.0", "alpha": 1.0, "input_scale": 1.0},
        {"bridge": "b0", "round": 1, "alpha": 1.0, "input_scale": 1.0},
        {"expert": "A", "module": "layers.0", "alpha": 1.0, "input_scale": 1.0},
    ]
    with scheduled_stack(model, {"A": model}, "layers", seq, ["layer_type"],
                         trace={"indices": [1], "positions": [-1]}, bridges={"b0": bridge}) as state:
        out = model(x)
        assert torch.allclose(out, torch.full_like(out, 7.0))
        assert state["bridge_calls"]["b0"] == 1
        assert state["layer_calls"] == 3
        assert state["trace"]["1"][0]["before"] == [[3.0, 3.0, 3.0, 3.0]]
        assert state["trace"]["1"][0]["after"] == [[3.0, 3.0, 3.0, 3.0]]

    # Step-scoped intervene: ablate dims [0, 2) on round 1 ONLY -> round 0 unaffected (3.0),
    # round 1 output becomes [0+1, 0+1, 6+1, 6+1] = [1, 1, 7, 7].
    seq_iv = [
        {"expert": "A", "module": "layers.0", "alpha": 1.0, "input_scale": 1.0},
        {"expert": "A", "module": "layers.0",
         "intervene": {"submodule": "proj", "primitive": "scale", "scale": 0.0,
                       "slice": {"dim": [0, 2]}, "where": "output"}},
    ]
    with scheduled_stack(model, {"A": model}, "layers", seq_iv, ["layer_type"]) as state:
        out_iv = model(x)
        assert state["intervene_hits"] == 1
        assert torch.allclose(out_iv[0, 0], torch.tensor([1.0, 1.0, 7.0, 7.0]))
    # Ensure hook is gone after context exits
    assert torch.allclose(model(x), torch.full_like(x, 3.0))

