from types import SimpleNamespace

import pytest
import torch

from atlas_runtime.cache_intervention import CacheExperiment, distribution_change
from atlas_runtime.cache_intervention_layout import cache_tensors
from atlas_runtime.cache_intervention_quant import prepare_intervention


class Attention(torch.nn.Module):
    """One causal attention block with [batch, time, heads, feature] storage."""
    def __init__(self):
        super().__init__()
        rng = torch.Generator().manual_seed(49)
        self.register_buffer("book", torch.randn(29, 2, 5, generator=rng))
        self.register_buffer("values", torch.randn(29, 2, 5, generator=rng))
        self.register_buffer("out", torch.randn(10, 13, generator=rng))
        self.calls = 0

    def forward(self, input_ids, past_key_values=None, use_cache=False):
        self.calls += 1
        q = self.book[input_ids]
        k, v = q, self.values[input_ids]
        if past_key_values is not None:
            old_k, old_v = past_key_values[0]
            k, v = torch.cat([old_k, k], 1), torch.cat([old_v, v], 1)
        scores = torch.einsum("bthd,bshd->bhts", q, k) / (q.shape[-1]**.5)
        offset = k.shape[1] - q.shape[1]
        causal = torch.arange(k.shape[1]) <= torch.arange(q.shape[1])[:, None] + offset
        probs = scores.masked_fill(~causal, -torch.inf).softmax(-1)
        logits = torch.einsum("bhts,bshd->bthd", probs, v).flatten(2) @ self.out
        return logits, ((k, v),) if use_cache else None


def test_nonstandard_layout_matches_independent_hard_rounding_per_suffix_and_byte():
    model = Attention()
    prefix = torch.tensor([[1, 4, 3, 7, 9], [3, 8, 4, 9, 1]])
    tails = {"one": torch.tensor([[2], [7]]), "three": torch.tensor([[2, 8, 3], [7, 1, 9]])}
    session = CacheExperiment(model, prefix, tails)
    assert model.training and session.setup_forwards == model.calls == 5
    assert all(s["shape"] == [2, 5, 2, 5] for s in session.slots)
    assert max(s["max_abs_logit_delta"] for s in session.controls.values()) < 2e-6
    req = dict(kind="value", bits=3, axis=-1, group=3, head_axis=2, heads=[1])
    identity = session.prefix_sha256(19)
    run = session.measure([req])
    assert run["forwards"] == 2 and model.calls == 7 and run["emitted_tokens"] == 0
    # 2*5*5 elements × 3 bits, plus ten rows with two FP32 scales each.
    assert run["bytes"]["original"] == 800
    assert run["bytes"]["encoded"] == 19 + 80
    assert run["bytes"]["payload"] == 600 + 19 + 80
    _, raw = model(prefix, use_cache=True)
    k, v = raw[0]
    edited = v.clone()
    for b in range(2):
        for t in range(5):
            for start in (0, 3):
                block = v[b, t, 1, start:start+3]
                scale = block.abs().max() / 3
                edited[b, t, 1, start:start+3] = (block / scale).round() * scale
    for name, tail in tails.items():
        ref, _ = model(tail, raw, True)
        actual, _ = model(tail, ((k, edited),), True)
        p = ref.double().softmax(-1)
        expected = (p * (p.log() - actual.double().log_softmax(-1))).sum(-1)
        assert torch.allclose(torch.tensor(run["panels"][name]["position_kl_nats"]).double(), expected)
        assert run["panels"][name]["mean_kl_nats"] > 0
    assert run == session.measure([req])
    assert session.prefix_sha256(256) == identity
    assert all(v["max_abs_logit_delta"] == 0 for v in session.measure([])["panels"].values())


def test_heterogeneous_layers_disjoint_heads_and_unsupported_choices():
    rng = torch.Generator().manual_seed(12)
    first, second = torch.randn(2, 3, 5, generator=rng), torch.randn(1, 4, 9, 7, generator=rng)
    cache = SimpleNamespace(layers=[SimpleNamespace(keys=first, values=first.clone()),
                                     SimpleNamespace(keys=second, values=second.clone())])
    slots = {(i, role): t for i, role, t in cache_tensors(cache)}
    a = dict(layer=0, kind="key", axis=-1, bits=2, head_axis=1, heads=[2])
    b = dict(layer=0, kind="key", axis=-1, bits=4, head_axis=1, heads=[0])
    c = dict(layer=1, kind="value", axis=2, group=5, bits=3)
    edited, cost = prepare_intervention(slots, [a, b, c])
    reversed_edits, reverse_cost = prepare_intervention(slots, [c, b, a])
    assert set(edited) == {(0, "key"), (1, "value")}
    assert all(torch.equal(v, reversed_edits[k]) for k, v in edited.items())
    assert torch.equal(edited[0, "key"][:, 1], first[:, 1])
    assert cost["payload"] == reverse_cost["payload"]
    with pytest.raises(ValueError, match="overlap"):
        prepare_intervention(slots, [a, a])
    with pytest.raises(ValueError, match="absent"):
        prepare_intervention(slots, [dict(a, layer=[0, 74])])
    with pytest.raises(ValueError, match="axis"):
        prepare_intervention(slots, [dict(a, axis=-4)])
    with pytest.raises(ValueError, match="head_axis"):
        prepare_intervention(slots, [{k:v for k,v in a.items() if k != "head_axis"}])
    with pytest.raises(ValueError, match="unrecognized"):
        prepare_intervention(slots, [dict(kind="value", axis=-1, bits=4, layre=0)])


def test_custom_slots_and_destructive_decoder_stay_isolated():
    class StateDecoder(Attention):
        def forward(self, ids, state=None, store=False):
            past = None
            if state is not None:
                past = ((state["memory"][0], state["memory"][1]),)
            scores, cached = super().forward(ids, past, store)
            if state is not None:
                state["memory"][0].fill_(45)
                state["counter"].append("touched")
            return scores, {"memory": list(cached[0]), "counter": []} if cached else None

    def call(model, ids, past, use_cache):
        return model(ids, past, use_cache)
    def layout(cache):
        for role, tensor in zip(("address", "content"), cache["memory"]):
            yield "inner", role, tensor
    decoder = StateDecoder()
    session = CacheExperiment(decoder, [2, 1, 4], {"a":[5, 6], "b":[12]}, forward=call, layout=layout)
    rules = [dict(layer="inner", kind="content", axis=-1, bits=3)]
    first = session.measure(rules)
    assert session.measure(rules) == first
    assert all(x["mean_kl_nats"] == 0 for x in session.measure([])["panels"].values())
    with pytest.raises(ValueError, match="shares native"):
        CacheExperiment(decoder, [1], {"a":[2]}, forward=call, layout=layout,
                        fork=lambda cache, slots, replacements: cache)
    assert decoder.training


def test_hf_gqa_prefill_returns_dynamic_cache_and_true_teacher_forced_logits():
    from transformers import LlamaConfig, LlamaForCausalLM

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(534)
        model = LlamaForCausalLM(LlamaConfig(vocab_size=43, hidden_size=24, intermediate_size=37,
                    num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2))
    before = {k:v.clone() for k,v in model.state_dict().items()}
    session = CacheExperiment(model, [2, 7, 1, 13, 3, 2, 6], {"a":[2, 9, 4], "b":[14]})
    assert len(session.slots) == 4
    assert all(s["shape"] == [1, 2, 7, 6] for s in session.slots)
    assert all(row["max_abs_logit_delta"] <= 1e-6 for row in session.controls.values())
    rules = [dict(kind="key", bits=3, axis=-2, group=4), dict(layer=1, kind="value", bits=2, axis=-1)]
    report = session.measure(rules)
    assert report["bytes"]["payload"] < report["bytes"]["original"]
    assert report["panels"]["a"]["vocabulary"] == 43 and report["panels"]["a"]["positions"] == 3
    assert max(p["mean_kl_nats"] for p in report["panels"].values()) > 0
    assert all(torch.equal(v, model.state_dict()[k]) for k,v in before.items())
    assert report == session.measure(rules)


def test_known_softmax_control_and_missing_cache():
    logits = torch.tensor([[[1., 2., -1.]]])
    assert distribution_change(logits, logits+3)["mean_kl_nats"] == pytest.approx(0., abs=1e-15)
    with pytest.raises(NotImplementedError, match="returned no editable cache"):
        CacheExperiment(Attention(), [0], {"s": [1]}, forward=lambda *_: (logits, None))


def test_custom_codec_can_return_an_in_place_result_without_mutating_the_observed_cache():
    _, cache = Attention()(torch.tensor([[0, 1, 2]]), use_cache=True)
    slots = {(i,r): t for i,r,t in cache_tensors(cache)}
    before = slots[0, "value"].clone()
    def replace(values, rule):
        constant = values.new_tensor(rule["constant"])
        return values.fill_(constant), {"constant": constant}
    values, cost = prepare_intervention(slots, [dict(kind="value", constant=.125)], codec=replace)
    assert torch.equal(slots[0, "value"], before)
    assert cost["pieces"][0]["changed_elements"] == int((before != .125).sum())
    assert cost["encoded"] == 4 and torch.eq(values[0, "value"], .125).all()


def test_conditional_bound_uses_the_native_prefix_and_the_declared_suffix_axes_without_forwarding():
    model = Attention()
    prefix, suffix = torch.tensor([[3, 9, 4, 2]]), torch.tensor([[12, 5]])
    session = CacheExperiment(model, prefix, {"next": suffix})
    before = model.calls
    layouts = {name: [0, 2, 1, 3] for name in ("query", "key", "value")}
    report = session.attention_bound(model.book[suffix], 0, [dict(kind="value", axis=-1, bits=3)],
                 tail_key=model.book[suffix], tail_value=model.values[suffix], layouts=layouts,
                 key_ranges=[[0, 5], [0, 6]], scale=5**-.5, return_contexts=True)
    assert model.calls == before
    assert report["unchanged_suffix_included"] and [r["visible_keys"] for r in report["rows"]] == [5, 6, 5, 6]
    contexts = torch.tensor([r["observed"]["context"] for r in report["rows"]])
    reconstructed = contexts.reshape(1, 2, 2, 5).transpose(1, 2).reshape(1, 2, 10) @ model.out
    native = model(torch.cat((prefix, suffix), dim=1))[0][:, -2:]
    torch.testing.assert_close(reconstructed, native, atol=2e-6, rtol=1e-6)
    assert all(r["bound"]["tv_upper"] == 0 for r in report["rows"])
