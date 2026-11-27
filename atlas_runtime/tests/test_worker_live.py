"""Token-boundary parameter edits on a causal model with an observable KV cache."""
from __future__ import annotations

import copy
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("live_test_worker", ROOT / "python" / "atlas_worker.py")
worker = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(worker)


class PrefixModel(torch.nn.Module):
    """Each cached state is the sum of embeddings already seen by this model."""

    def __init__(self, dtype=torch.float32):
        super().__init__()
        self.config = SimpleNamespace(vocab_size=3)
        self.emb = torch.nn.Embedding.from_pretrained(
            torch.tensor([[2, 0], [3, 1], [0, 3]], dtype=dtype))
        self.readout = torch.nn.Linear(2, 3, bias=False, dtype=dtype)
        with torch.no_grad():
            self.readout.weight.copy_(torch.tensor([[1, 0], [0, 1], [0, -1]], dtype=dtype))
        self.calls = []
        self.fail_next = False

    def forward(self, input_ids, past_key_values=None, use_cache=False):
        self.calls.append((input_ids.shape[1], past_key_values is not None))
        values = self.emb(input_ids).cumsum(dim=1)
        if past_key_values is not None:
            values = values + past_key_values["state"]
        if self.fail_next:
            self.fail_next = False
            # HF DynamicCache can be mutated even when the forward later fails.
            if past_key_values is not None:
                past_key_values["state"].zero_()
            raise RuntimeError("forward interrupted")
        previous = 0 if past_key_values is None else past_key_values["length"]
        past = ({"state": values[:, -1:, :].clone(), "length": previous + input_ids.shape[1]}
                if use_cache else None)
        return SimpleNamespace(logits=self.readout(values), past_key_values=past)


def station(model, monkeypatch):
    runner = worker.Worker(SimpleNamespace(device="cpu"))
    calls = {"load": [], "unload": []}
    loaded = SimpleNamespace(model=model, manifest={"weight_hash": "fixture"})

    def load(spec, adapter=""):
        calls["load"].append(spec)
        return loaded

    def unload(spec, adapter=""):
        calls["unload"].append(spec)
        return True

    monkeypatch.setattr(runner, "load", load)
    monkeypatch.setattr(runner, "unload", unload)

    def request(action, **kwargs):
        records = runner.handle({"op": "live", "session": "test-session", "action": action, **kwargs})
        assert len(records) == 1
        return records[0]["done"]["live"]

    return request, calls


def at(state):
    return {"expected_revision": state["revision"], "expected_position": state["position"]}


def test_reference_token_is_scored_from_the_full_distribution_and_preserves_true_top_one(monkeypatch):
    import hashlib
    request, _ = station(PrefixModel(), monkeypatch)
    state = request("open", model="specimen", input_ids=[0, 1])
    row = request("step", reference_token=2, hash_logits=True, include_logits=True, **at(state))
    logits = torch.tensor(row["logits"])
    assert row["token"] == 2 and row["top_logits"][0]["token"] == logits.argmax().item() != 2
    assert row["full_logits_sha256"] == hashlib.sha256(logits.numpy().tobytes()).hexdigest()
    assert row["reference_nll_nats"] == -logits.log_softmax(0)[2].item()
    assert (row["position"], row["reference_positions"], row["emitted_tokens"]) == (1, 1, 0)
    follow = request("step", **at(row))
    assert follow["token_source"] == "model" and follow["forward"] == "decode"
    assert (follow["position"], follow["reference_positions"], follow["emitted_tokens"]) == (2, 1, 1)


def test_dynamics_uses_the_sampled_forward_and_last_token(monkeypatch):
    model = PrefixModel()
    request, _ = station(model, monkeypatch)
    state = request("open", model="specimen", input_ids=[0, 1],
                    observe={"modules": ["emb"], "top_k": 2})
    frame = request("step", **at(state))
    assert len(model.calls) == 1
    assert frame["activation_moments"] == [{"name": "emb", "sum_sq": 10.0, "elements": 2}]
    assert frame["top_logits"] == [{"token": 0, "logit": 5.0}, {"token": 1, "logit": 1.0}]
    assert not model.emb._forward_hooks
    assert "logits" not in frame


def test_unsubscribed_layers_stay_missing_and_unknown_modules_are_rejected(monkeypatch):
    model = PrefixModel()
    request, _ = station(model, monkeypatch)
    with pytest.raises(ValueError, match="absent"):
        request("open", model="specimen", input_ids=[0], observe={"modules": ["absent"]})
    state = request("open", model="specimen", input_ids=[0])
    frame = request("step", **at(state))
    assert frame["activation_moments"] == []
    assert frame["layer_note"]
    assert frame["top_logits"] == [{"token": 0, "logit": 2.0}]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_first_post_edit_token_uses_revised_full_prefix_on_same_model(monkeypatch, dtype):
    model = PrefixModel(dtype)
    base = copy.deepcopy(model)
    oracle = copy.deepcopy(model)
    request, calls = station(model, monkeypatch)
    start = request("open", model="specimen", input_ids=[0, 1])
    assert (start["revision"], start["position"], start["prompt_length"]) == (0, 0, 2)
    assert {p["name"] for p in request("parameters")["parameters"]} == {"emb.weight", "readout.weight"}
    address = model.emb.weight.data_ptr()
    first = request("step", **at(start))
    assert first["tokens"] == [0, 1, 0]
    patch = {"parameter": "emb.weight", "op": "set", "start": 0, "stop": 2, "value": -4}
    edited = request("edit", edits=[patch], metric_inline_limit=1, **at(first))
    assert (edited["revision"], edited["position"], edited["effective_position"]) == (1, 1, 1)
    assert edited["edits"][0]["before_digest"] != edited["edits"][0]["after_digest"]
    assert model.emb.weight.data_ptr() == address
    with torch.no_grad():
        oracle.emb.weight[0].fill_(-4)
        prefix = torch.tensor([first["tokens"]])
        expected = oracle(prefix).logits[0, -1]
        baseline = base(prefix).logits[0, -1]
    assert expected.argmax() != baseline.argmax()
    second = request("step", include_logits=True, **at(edited))
    assert second["logits"] == expected.tolist()
    assert second["token"] == expected.argmax().item()
    assert second["tokens"] == first["tokens"] + [second["token"]]
    third = request("step", **at(second))
    assert model.calls == [(2, False), (3, False), (1, True)]
    assert calls["load"] == ["specimen"]
    assert request("close", **at(third))["closed"]
    assert calls["unload"] == ["specimen"]
    with pytest.raises(ValueError):
        request("status")


def test_rejected_edits_and_stale_steps_leave_resident_state_intact(monkeypatch):
    model = PrefixModel()
    request, _ = station(model, monkeypatch)
    start = request("open", model="specimen", input_ids=[0, 1])
    first = request("step", **at(start))
    weights = model.emb.weight.detach().clone()
    with pytest.raises(ValueError, match="position"):
        request("edit", edits=[{"parameter": "emb.weight", "op": "zero"}],
                metric_inline_limit=1, **at(start))
    with pytest.raises(KeyError, match="absent"):
        request("edit", edits=[{"parameter": "emb.weight", "op": "zero"},
                               {"parameter": "absent", "op": "zero"}],
                metric_inline_limit=1, **at(first))
    assert torch.equal(model.emb.weight, weights)
    assert request("status")["revision"] == 0
    edited = request("edit", edits=[{"parameter": "emb.weight", "op": "zero"}],
                     metric_inline_limit=1, **at(first))
    with pytest.raises(ValueError, match="revision"):
        request("step", **at(first))
    assert request("status")["tokens"] == first["tokens"]
    assert request("step", **at(edited))["position"] == 2


def test_partly_applied_edit_is_rolled_back_on_metric_failure(monkeypatch):
    from atlas_runtime import ir_eval

    def failed_metric(*args, **kwargs):
        raise RuntimeError("metric interrupted")

    monkeypatch.setattr(ir_eval, "evaluate", failed_metric)
    model = PrefixModel()
    request, _ = station(model, monkeypatch)
    opened = request("open", model="specimen", input_ids=[0, 1])
    before = {key: value.clone() for key, value in model.named_parameters()}
    with pytest.raises(RuntimeError, match="metric interrupted"):
        request("edit", **at(opened), metric_inline_limit=1, edits=[
            {"parameter": "emb.weight", "op": "zero"},
            {"parameter": "readout.weight", "op": "set", "value": 5, "start": 0, "stop": 1},
        ])
    assert all(torch.equal(value, before[key]) for key, value in model.named_parameters())
    assert request("status") == opened


def test_reversible_bfloat16_edit_hashes_original_storage_and_restores():
    import hashlib

    from atlas_runtime.parameter_edit import ParameterEditSpec, apply_parameter_edit

    # Two BF16 words, including negative zero, pin the byte representation.
    bits = torch.tensor([-32768, 16256], dtype=torch.int16)
    original = bits.clone()
    tensor = bits.view(torch.bfloat16)
    expected = "sha256:" + hashlib.sha256(original.numpy().tobytes()).hexdigest()
    with apply_parameter_edit({"w": tensor}, [ParameterEditSpec("w", "zero")], 1) as change:
        assert change.readings[0]["before_digest"] == expected
        assert change.readings[0]["after_digest"] != expected
    assert torch.equal(bits, original)


def test_failed_forward_discards_possibly_mutated_cache_before_retry(monkeypatch):
    model = PrefixModel()
    request, _ = station(model, monkeypatch)
    opened = request("open", model="specimen", input_ids=[0, 1])
    first = request("step", **at(opened))
    model.fail_next = True
    with pytest.raises(RuntimeError, match="interrupted"):
        request("step", **at(first))
    assert request("status")["position"] == first["position"]
    result = request("step", include_logits=True, **at(first))
    assert model.calls == [(2, False), (1, True), (3, False)]
    assert result["logits"] == model(torch.tensor([first["tokens"]])).logits[0, -1].tolist()


def test_live_eos_and_no_cache_are_observed_at_token_boundaries(monkeypatch):
    model = PrefixModel()
    request, _ = station(model, monkeypatch)
    opened = request("open", model="specimen", input_ids=[0, 1], use_cache=False, eos_token_id=0)
    first = request("step", **at(opened))
    assert first["finished"] and first["token"] == 0
    with pytest.raises(ValueError, match="finished"):
        request("step", **at(first))
    assert model.calls == [(2, False)]


def test_disabling_cache_also_disables_model_default_cache_allocation(monkeypatch):
    class CacheByDefault(PrefixModel):
        def forward(self, input_ids, past_key_values=None, use_cache=True):
            self.last_cache_request = use_cache
            return super().forward(input_ids, past_key_values, use_cache)

    model = CacheByDefault()
    request, _ = station(model, monkeypatch)
    opened = request("open", model="specimen", input_ids=[0, 1], use_cache=False)
    one = request("step", **at(opened))
    two = request("step", **at(one))
    assert two["forward"] == "full_prefix"
    assert model.last_cache_request is False
    assert model.calls == [(2, False), (3, False)]
