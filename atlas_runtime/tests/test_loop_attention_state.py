import pytest
import torch
from atlas_runtime.loop_attention_state import LoopAttentionState


class Attention(torch.nn.Module):
    def forward(self, hidden_states, past_key_values=None, position=None):
        q, k, v = hidden_states, hidden_states + 2, hidden_states + 3
        if past_key_values is not None:
            k, v = past_key_values.update(k, v, 0, {"cache_position": position})
        return q * k + v


class Layer(torch.nn.Module):
    kind = "global"

    def __init__(self):
        super().__init__()
        self.attention = Attention()


def state(policy):
    return LoopAttentionState({"kind_attribute": "kind", "attention_module": "attention",
                               "cache_argument": "past_key_values", "position_argument": "position", "policies": {"global": policy}})


def call(memory, layer, value, round_id, expert="A", position=None):
    spec = {"module": "layers.0", "expert": expert, "round": round_id}
    hidden = torch.full((1, 1, 2, 1), value)
    position = torch.arange(2) if position is None else position
    with memory.bind(layer, spec, {}) as kw:
        return layer.attention(hidden_states=hidden, position=position, **kw)


@pytest.mark.parametrize("policy,expected", [("refresh", 13.), ("first_kv", 10.), ("first_output", 7.), ("first_input", 7.)])
def test_policy_semantics_preserve_new_query_or_declared_anchor(policy, expected):
    memory = state(policy); layer = Layer(); memory.begin_sample()
    assert torch.all(call(memory, layer, 1., 0) == 7.)
    assert torch.all(call(memory, layer, 2., 1, "B") == expected)
    assert "forward" not in layer.attention.__dict__


def test_no_cross_sample_state_and_cross_expert_reuse_is_recorded():
    memory = state("first_kv"); layer = Layer(); memory.begin_sample()
    call(memory, layer, 1., 0); call(memory, layer, 2., 1, "B")
    assert memory.receipt["by_kind"]["global"]["cross_expert_kv_reuses"] == 1
    assert memory.receipt["by_kind"]["global"]["max_kv_tokens"] == 2
    memory.begin_sample()
    assert torch.all(call(memory, layer, 2., 0) == 13.)


@pytest.mark.parametrize("policy", ["first_kv", "first_output", "first_input"])
def test_token_position_changes_fail_and_restore_hook(policy):
    memory = state(policy); layer = Layer(); memory.begin_sample()
    call(memory, layer, 1., 0)
    with pytest.raises(ValueError, match="positions changed"):
        call(memory, layer, 2., 1, position=torch.tensor([2, 3]))
    assert "forward" not in layer.attention.__dict__


def test_missing_first_round_is_not_filled_by_later_round():
    memory = state("first_kv"); layer = Layer(); memory.begin_sample()
    with pytest.raises(ValueError, match="no first-round"):
        call(memory, layer, 2., 1)


def test_missing_attention_execution_is_not_a_successful_intervention():
    memory = state("first_kv"); layer = Layer(); memory.begin_sample()
    with pytest.raises(RuntimeError, match="did not execute"):
        with memory.bind(layer, {"module": "layers.0", "expert": "A", "round": 0}, {}):
            pass
    assert "forward" not in layer.attention.__dict__


def test_ignored_cache_argument_is_not_a_successful_intervention():
    memory = state("first_kv"); layer = Layer(); memory.begin_sample()
    layer.attention.forward = lambda hidden_states, **kwargs: hidden_states
    original = layer.attention.forward
    with pytest.raises(RuntimeError, match="did not execute"):
        call(memory, layer, 2., 0)
    assert layer.attention.forward is original
