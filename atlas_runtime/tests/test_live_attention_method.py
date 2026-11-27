from types import SimpleNamespace

import pytest
import torch

from atlas_runtime.attention_observation_contract import verify_event
from atlas_runtime.model_identity import state_sha256
from atlas_runtime.resident_methods import resolve


class _Resident(torch.nn.Module):
    def __init__(self, attempt=None):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([.5, 1.25]))
        self.register_buffer("held", torch.tensor([2., 3.]))
        self.attempt = attempt

    def forward(self, input_ids, use_cache=True):
        assert use_cache is False
        if self.attempt == "write through a view":
            self.weight.view(2)[0].add_(5.)
        if self.attempt == "replace buffer":
            self.held = torch.zeros_like(self.held)
        if self.attempt == "use rng":
            torch.rand(1)
        x = input_ids.float()[..., None] * self.weight
        q = x.unsqueeze(1)
        return torch.nn.functional.scaled_dot_product_attention(q, q, q, is_causal=True)


def resident(attempt=None):
    model = _Resident(attempt).eval()
    loaded = SimpleNamespace(model=model, manifest={}, meta={})
    return SimpleNamespace(spec="test:resident", model=model, loaded=loaded, device="cpu", session="resident",
                           tokens=[4, 7, 12], position=1, revision=2, _readout_revision=3,
                           base_model_digest=None, weight_chain="actual-parent", execution_program_id=None,
                           _past=(torch.tensor([1.]),), _prediction=(torch.tensor([2.]),))


def test_resident_method_uses_only_the_sealed_current_prefix_and_boundary():
    method, read_only = resolve("attention_observe")
    assert read_only
    live = resident()
    held = (live._past, live._prediction)
    result = method(live, {"method": "attention_observe", "expected_readout_revision": 3})
    assert result["committed"] is False
    observation = result["observation"]
    assert observation["model_forward_calls"] == 1 and observation["status"] == "observed"
    assert observation["resident_replay"]["input_ids"] == [4, 7, 12]
    assert observation["resident_replay"]["resident_past_passed"] is False
    event, = observation["events"]
    verify_event(event)
    assert event["subject"] == observation["subject"]
    assert tuple(event["subject"][name] for name in ("session", "boundary", "position", "readout_revision")) == (
        "resident", 2, 1, 3)
    assert observation["state_before"] == observation["state_after"] == state_sha256(live.model, 4096)
    assert all(current is original for current, original in zip((live._past, live._prediction), held))
    with pytest.raises(ValueError, match="readout changed"):
        method(live, {"expected_readout_revision": 2})
    with pytest.raises(ValueError, match="observation selectors"):
        method(live, {"input_ids": [100]})


@pytest.mark.parametrize(("attempt", "reason"), [("write through a view", "stored state mutation"),
                                                ("replace buffer", "register or replace state"),
                                                ("use rng", "consumed Torch RNG")])
def test_rejected_resident_reads_preserve_weights_buffers_and_rng(attempt, reason):
    method, _ = resolve("attention_observe")
    live = resident(attempt)
    before = state_sha256(live.model, 4096)
    original_buffer = live.model.held
    rng = torch.random.get_rng_state()
    with pytest.raises((ValueError, NotImplementedError), match=reason):
        method(live, {})
    assert live.model.held is original_buffer
    assert state_sha256(live.model, 4096) == before
    assert torch.equal(torch.random.get_rng_state(), rng)
