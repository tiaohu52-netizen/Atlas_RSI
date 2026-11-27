from types import SimpleNamespace

import pytest
import torch

from atlas_runtime.declaration import declare
from atlas_runtime.slots_table import TableSlot
from atlas_runtime.tests.test_table_slot import make_spec


class WidthCollision(torch.nn.Module):
    def __init__(self, shared=False):
        super().__init__()
        self.config = SimpleNamespace(vocab_size=4)
        self.emb = torch.nn.Embedding.from_pretrained(torch.eye(4))
        self.last_hidden_state = torch.nn.Linear(4, 4, bias=False)
        self.next_scores = self.last_hidden_state if shared else torch.nn.Linear(4, 4, bias=False)
        for layer in (self.last_hidden_state, self.next_scores):
            layer.weight.data.copy_(torch.eye(4))
        self.calls = 0

    def forward(self, input_ids):
        self.calls += 1
        hidden = self.last_hidden_state(self.emb(input_ids))
        return SimpleNamespace(logits=self.next_scores(hidden), hidden=hidden)


def test_geometry_stays_a_candidate_and_does_not_create_token_observables():
    from atlas_runtime.decl_v3 import to_v3
    model = WidthCollision()
    man = declare(model)
    assert model.calls == 0
    assert man["capabilities"]["has_lm_head"] is None
    assert man["output_head"]["shape_candidates"] == ["last_hidden_state", "next_scores"]
    assert not man["roles"].get("lm_head")
    assert all(o["computes"] != "nll" for o in to_v3(man)["observables"])


@pytest.mark.parametrize("shared", [False, True])
def test_real_table_changes_only_returned_logits_and_only_once(shared):
    model = WidthCollision(shared).eval()
    ids = torch.tensor([[1, 1]])
    with torch.no_grad():
        base = model(ids)
        slot = TableSlot(make_spec(channel="decode_bias", weight=2., n=1), table={(1,):[3]})
        slot.attach(model, declare(model))
        result = model(ids)
        slot.detach()
    assert torch.equal(result.hidden, base.hidden)
    expected = base.logits.clone()
    expected[..., 3] += 2
    assert torch.equal(result.logits, expected)
    assert torch.equal(model(ids).logits, base.logits) and model.calls == 3


def test_observation_records_the_real_visit_and_functional_outputs_stay_measurable():
    from atlas_runtime.output_head import observe
    model = WidthCollision(shared=True)
    manifest = declare(model)
    assert manifest["output_head"]["aliases"]["last_hidden_state"] == ["next_scores"]
    request = {"inputs": {"input_ids": [[1, 1]]}}
    row = observe(model, manifest, request, "cpu")
    assert row["matching_visits"] == [{"module":"last_hidden_state", "visit":2}]
    assert model.calls == 1 and not any(m._forward_hooks for m in model.modules())

    class Functional(WidthCollision):
        def forward(self, input_ids):
            out = super().forward(input_ids)
            return {"future": (out.logits.clone() + .25, )}
    direct = Functional()
    found = observe(direct, declare(direct), dict(request, output_path=["future", 0]), "cpu")
    assert found["matching_visits"] == [] and found["shape"] == [1, 2, 4]
    spec = make_spec(channel="decode_bias", weight=2., n=1)
    spec.attach["output_path"] = ["future", 0]
    slot = TableSlot(spec, table={(1,):[3]})
    x = torch.tensor([[1, 1]])
    expected = direct(x)["future"][0].clone()
    expected[..., 3] += 2
    slot.attach(direct, declare(direct))
    assert torch.equal(direct(x)["future"][0], expected)
    slot.detach()


def test_both_ngram_writers_leave_hidden_only_models_unmodified(tmp_path):
    from atlas_runtime.ngram_table import NgramTable
    from atlas_runtime.slots import NGramGuidanceSlot, SlotSpec
    class Hidden(WidthCollision):
        def forward(self, input_ids):
            signal = self.last_hidden_state(self.emb(input_ids))
            self.previous = signal
            return SimpleNamespace(last_hidden_state=signal)

    model = Hidden().eval()
    x = torch.tensor([[1, 1]])
    original = model(x).last_hidden_state.clone()
    filename = str(tmp_path/"ngram.npz")
    NgramTable.build([[1, 3, 1, 3]], n=1).save(filename)
    guidance = NGramGuidanceSlot(SlotSpec(key="s", kind="ngram_table", attach={}, effect="forward",
                                params={"table":filename, "lam":.5, "eps":1e-3}))
    table = TableSlot(make_spec(channel="decode_bias", weight=1., n=1), table={(1,):[3]})
    for slot in (guidance, table):
        slot.attach(model, declare(model))
        if slot is guidance:
            guidance.set_batch(x)
        with torch.no_grad(), pytest.raises(ValueError, match="token scores"):
            model(x)
        assert torch.equal(model.previous, original)
        slot.detach()


def test_physical_head_protection_includes_overlaps_and_keeps_disjoint_views():
    from atlas_runtime.quant import target_linears
    from atlas_runtime.tensor_alias import shares_elements

    class Shared(WidthCollision):
        def get_output_embeddings(self):
            return self.next_scores
    model = Shared()
    depth = torch.arange(32.).view(4, 8)
    model.next_scores.weight = torch.nn.Parameter(depth[:, ::2])
    model.last_hidden_state.weight = torch.nn.Parameter(depth[:, 1::2])
    model.overlap = torch.nn.Linear(4, 4, bias=False)
    model.overlap.weight = torch.nn.Parameter(depth[:, 2:6])
    assert target_linears(model, declare(model)) == ["last_hidden_state"]
    assert set(target_linears(model, declare(model), skip_roles=())) == {"last_hidden_state", "next_scores", "overlap"}
    base = torch.arange(100, dtype=torch.uint8)
    views = [base.as_strided((3, 4), (i, j), k) for i,j,k in [(1, 3, 1),(5, 1, 0),(8, 2, 0),(8, 2, 1),
                                                               (2, 2, 1),(0, 3, 8),(7, 6, 17),(2, 5, 12)]]
    views += [base[8:40].view(torch.int16).view(4, 4).T, base[80:85], base[:0]]
    def addresses(t):
        from itertools import product
        return {t.data_ptr() + (sum(i*s for i,s in zip(indices,t.stride())) * t.element_size()) + byte
                for indices in product(*(range(n) for n in t.shape)) for byte in range(t.element_size())}
    for a in views:
        for b in views:
            assert shares_elements(a, b) == bool(addresses(a) & addresses(b))


def test_space_probe_measures_weight_tying_and_output_geometry():
    from atlas_runtime.probes.base import Batch, ProbeContext
    from atlas_runtime.probes.space_geom import SpaceGeomProbe
    class Shared(WidthCollision):
        def get_output_embeddings(self):
            return self.next_scores
    model = Shared()
    ids = torch.tensor([[1, 2]])
    def sample():
        ctx = ProbeContext(model, declare(model), Batch("row", ids, ids))
        return next(b for b in SpaceGeomProbe().collect(ctx) if b.key.endswith("unembed_sample"))
    model.next_scores.weight = model.emb.weight
    assert sample().meta["weight_tied"] is True
    model.next_scores.weight = torch.nn.Parameter(model.emb.weight.detach().clone())
    assert sample().meta["weight_tied"] is False
    model.next_scores = torch.nn.Linear(7, 2, bias=False)
    result = sample()
    assert result.value.shape == (2, 7) and len(result.axes["feature"].labels) == 7


def test_native_loss_and_returned_logits_share_the_edit_on_a_declared_head():
    from transformers import GPT2Config, GPT2LMHeadModel
    model = GPT2LMHeadModel(GPT2Config(vocab_size=5, n_layer=1, n_head=1, n_embd=8, n_positions=8,
                                      bos_token_id=0, eos_token_id=4)).eval()
    x = torch.tensor([[1, 3, 1, 2]])
    slot = TableSlot(make_spec(channel="both", weight=2., n=1), table={(1,):[3]})
    with torch.no_grad():
        baseline = model(input_ids=x, labels=x)
        slot.attach(model, declare(model))
        result = model(input_ids=x, labels=x)
        expected = baseline.logits.clone()
        expected[:, [0, 2], 3] += 2
        assert torch.equal(result.logits, expected)
        assert result.loss.item() == pytest.approx(torch.nn.functional.cross_entropy(expected[0, :-1], x[0, 1:]).item())
        slot.detach()


def test_scoped_observed_visit_can_bind_an_undeclared_native_loss():
    from atlas_runtime.output_head import observe
    class Labelled(WidthCollision):
        def forward(self, input_ids, labels=None):
            out = super().forward(input_ids)
            if labels is not None:
                out.loss = torch.nn.functional.cross_entropy(out.logits.reshape(-1, 4), labels.reshape(-1))
            return out
    model = Labelled(shared=True)
    ids = torch.tensor([[1, 1]])
    target = torch.full_like(ids, 3)
    man = declare(model)
    match, = observe(model, man, {"inputs":{"input_ids":ids}}, "cpu")["matching_visits"]
    spec = make_spec(channel="both", weight=2., n=1)
    spec.attach["source_visit"] = match
    table = TableSlot(spec, table={(1,):[3]})
    with torch.no_grad():
        base = model(ids, labels=target)
        table.attach(model, man)
        actual = model(ids, labels=target)
        expected = base.logits.clone()
        expected[..., 3] += 2
        assert torch.equal(actual.hidden, base.hidden) and torch.equal(actual.logits, expected)
        assert torch.equal(actual.loss, torch.nn.functional.cross_entropy(expected.reshape(-1, 4), target.reshape(-1)))
        table.detach()


def test_unresolved_head_protection_can_use_the_measured_binding():
    from atlas_runtime.output_head import observe
    from atlas_runtime.quant import target_linears
    model = WidthCollision()
    man = declare(model)
    with pytest.raises(ValueError, match="role_bindings.lm_head"):
        target_linears(model, man)
    match, = observe(model, man, {"inputs":{"input_ids":[[0, 1]]}}, "cpu")["matching_visits"]
    assert target_linears(model, man, role_bindings={"lm_head":[match["module"]]}) == ["last_hidden_state"]
    assert target_linears(model, man, skip_roles=("embed-like",)) == ["last_hidden_state","next_scores"]


def test_returned_array_stays_observable_without_a_module_inventory():
    import numpy as np
    from atlas_runtime.output_head import observe
    class ArrayModel:
        def forward(self, **inputs):
            return {"scores": np.eye(4, dtype=np.float32)[inputs["codes"].numpy()]}
    result = observe(ArrayModel(), {}, {"inputs":{"codes":[[1, 0]]}, "output_path":["scores"], "vocab_size":4}, "cpu")
    assert result["shape"] == [1, 2, 4] and result["matching_visits"] == []
    assert result["n_forward"] == 1 and result["training"] is None


def test_concurrent_forwards_do_not_exchange_ngram_contexts():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    barrier = Barrier(2, timeout=10)
    class Concurrent(WidthCollision):
        def forward(self, input_ids):
            value = super().forward(input_ids)
            barrier.wait()
            return value
    model = Concurrent(shared=True)
    slot = TableSlot(make_spec(channel="decode_bias", weight=2., n=1), table={(0,):[2], (1,):[3]})
    slot.attach(model, declare(model))
    def run(token):
        with torch.no_grad():
            return model(torch.tensor([[token]])).logits[0,0]
    with ThreadPoolExecutor(max_workers=2) as pool:
        a,b = pool.map(run, (0,1))
    assert a.tolist() == [1.,0.,2.,0.] and b.tolist() == [0.,1.,0.,2.]
    slot.detach()
