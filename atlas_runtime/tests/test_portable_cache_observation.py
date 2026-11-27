from types import SimpleNamespace

import pytest
import torch

from atlas_runtime.live_generation import LiveGeneration
from atlas_runtime.loop_replay import cached_replay
from atlas_runtime.nodes.generation import run_greedy_generation


class RearrangedCacheLM(torch.nn.Module):
    """Prefix sum with identical logits for multiple physical layouts. Keys go back into forward."""
    def __init__(self, layout):
        super().__init__()
        self.layout = layout
        self.config = SimpleNamespace(vocab_size=7)
        self.head = torch.nn.Linear(1, 7, bias=False)
        self.head.weight.data.copy_(torch.arange(7).view(-1, 1))
        self.calls = []

    def forward(self, input_ids, past_key_values=None, use_cache=True, return_dict=True, **kwargs):
        batch, count = input_ids.shape
        self.calls.append(count)
        if past_key_values is None:
            old = input_ids[:, :0]
        elif self.layout == "transposed":
            old = past_key_values[0][0][:, 0]
        else:
            old = past_key_values[0][1][:, :, 0, 0]
        stored = torch.cat((old, input_ids), dim=1)
        logits = self.head(stored.cumsum(1)[:, -count:, None].float())
        v = stored[:, :, None].expand(batch, -1, 3)
        kv = (v.transpose(1, 2), v) if self.layout == "transposed" else (v[:, :, None], v[:, :, None])
        return SimpleNamespace(logits=logits, past_key_values=(kv,) if use_cache else None)


@pytest.mark.parametrize("layout", ["transposed", "sequence_first"])
def test_no_shape_axis_is_implicitly_a_token_clock(layout):
    net = RearrangedCacheLM(layout)
    x = torch.tensor([[1, 2, 3, 4]])
    with torch.no_grad():
        result = run_greedy_generation(net, x, 3)
    assert result.cache["consistent"] is True
    assert result.cache["final_len"] == 6
    assert result.cache["lengths"][-2:] == [5, 6]
    axes = [w["axis"] for w in result.cache["growth_witnesses"]]
    assert axes == ([2, 1] if layout == "transposed" else [1, 1])
    assert net.calls == [4, 1, 1]
    net.calls.clear()
    live = LiveGeneration("test", "specimen", SimpleNamespace(model=net,
                          manifest={"capabilities": {"has_lm_head": True}}), "cpu", x[0].tolist(), None, True)
    results = [live.step(True, reference_token=t) for t in (0, 2, 1)]
    assert [row["forward"] for row in results] == ["prefill", "decode", "decode"]
    assert net.calls == [4, 1, 1]
    for index, row in enumerate(results):
        ids = live.tokens[:len(x[0])+index]
        expected = net(torch.tensor([ids]), use_cache=False).logits[0, -1]
        assert torch.equal(torch.tensor(row["logits"]), expected)
    net.calls.clear()
    receipt, rows = cached_replay(net, "cpu", {"prefix_ids": x[0].tolist(), "target_ids": [1, 0, 3]}, 0, 2)
    assert receipt["cache_length"] == 6 and rows.shape == (3, 7)
    assert net.calls == [4, 1, 1]


def test_input_vocab_does_not_make_classifier_scores_token_probabilities():
    from transformers import BertConfig, BertForSequenceClassification
    from atlas_runtime.nodes.generation import looks_like_causal_lm
    classifier = BertForSequenceClassification(BertConfig(vocab_size=19, hidden_size=8, num_attention_heads=2,
                                                num_hidden_layers=1, intermediate_size=16, num_labels=3)).eval()
    assert not looks_like_causal_lm(classifier)
    with pytest.raises(NotImplementedError, match="token"):
        run_greedy_generation(classifier, torch.tensor([[2, 4, 7]]), 1)


def test_growth_witness_distinguishes_logical_length_from_fixed_backing_capacity():
    from atlas_runtime.nodes.cache_length import CacheLengthObservation
    clock = CacheLengthObservation()
    body = {"arbitrarily_named": torch.ones(1, 3, 4), "scratch": torch.ones(1, 8, 5)}
    assert clock.observe(body, 4) is None
    body["arbitrarily_named"] = torch.ones(1, 3, 5)
    assert clock.observe(body, 1) == 5 and clock.previous == 4
    assert clock.source == "observed_tensor_growth"
    assert clock.observe(body, 1) is None and clock.source is None
    declared = CacheLengthObservation()
    assert declared.observe(dict(body, length=9), 1) == 9
    assert declared.source == "cache_reported"


def test_layer_indexed_counts_never_choose_a_privileged_first_layer():
    from atlas_runtime.nodes.cache_length import reported_length
    class PerLayer:
        def __init__(self, counts):
            self.layers = counts

        def get_seq_length(self, layer):
            return self.layers[layer]
    assert reported_length(PerLayer({"left": 7, "right": 7})) == 7
    assert reported_length(PerLayer({0: 3, 1: 9})) is None
    assert reported_length(PerLayer({})) is None


def test_undeclared_custom_model_requires_token_coordinates_for_narrow_class_scores():
    class ClassScores(torch.nn.Module):
        config = {"vocab_size": 5}

        def forward(self, input_ids):
            return {"logits": torch.ones(input_ids.shape[0], 2)}
    with pytest.raises(NotImplementedError, match="output-to-token mapping"):
        run_greedy_generation(ClassScores(), torch.tensor([[1, 2]]), 2)


def test_framed_capture_reads_the_prefill_extent_from_a_real_suffix_transition(monkeypatch):
    from atlas_runtime import capture_taps
    from atlas_runtime.capture_context import framed_extract

    class MappingOutput(RearrangedCacheLM):
        def forward(self, *args, **kwargs):
            return vars(super().forward(*args, **kwargs))

    def capture(model, declaration, ids, *, forward_call, **kwargs):
        return forward_call(torch.tensor([ids]))["logits"], []

    monkeypatch.setattr(capture_taps, "run_capture", capture)
    model = MappingOutput("transposed").eval()
    ids = [1, 2, 3, 4, 5, 6]
    req = {"forward_context": {"position_ids": list(range(len(ids))), "cached_prefix_length": 4}}
    out, _, evidence = framed_extract(model, req, ids, {}, None, "cpu", None)
    assert evidence["cache_length_after_prefill"] == 4 and evidence["cache_length_after_suffix"] == 6
    assert evidence["cache_length_source"] == "observed_tensor_growth" and model.calls == [4, 2]
    direct = model(torch.tensor([ids]), use_cache=False)
    assert torch.equal(out, direct["logits"][:, 4:])
