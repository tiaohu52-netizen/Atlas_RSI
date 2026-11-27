"""Public resident actions must preserve the actual parent between candidate forwards."""
from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace
import json

import pytest
import torch

from atlas_runtime.tests.test_worker_live import at, station
from atlas_runtime.contract.formats import worker_protocol_format


class TwoPaths(torch.nn.Module):
    def __init__(self, dtype=torch.float32):
        super().__init__()
        self.config = SimpleNamespace(vocab_size=8)
        self.emb = torch.nn.Embedding.from_pretrained(torch.tensor(
            [[1, 0]] * 3 + [[0, 1]] * 3 + [[1, 0], [0, 1]], dtype=dtype))
        self.a = torch.nn.Linear(2, 8, bias=False, dtype=dtype)
        self.b = torch.nn.Linear(2, 8, bias=False, dtype=dtype)
        with torch.no_grad():
            self.a.weight.zero_()
            self.b.weight.zero_()
        self.calls = []

    def forward(self, input_ids, past_key_values=None, use_cache=False):
        self.calls.append((input_ids.tolist(), use_cache, past_key_values is not None))
        x = self.emb(input_ids).cumsum(dim=1)
        if past_key_values is not None:
            x = x + past_key_values["state"]
        previous = past_key_values["length"] if past_key_values is not None else 0
        cache = {"state": x[:, -1:], "length": previous + x.shape[1]} if use_cache else None
        return SimpleNamespace(logits=self.a(x) + self.b(x), past_key_values=cache)


def study():
    return {
        "schema": "atlas.cooperative_edit_study/1", "id": "two-paths", "source": "fixture/training",
        "regions": [{"id": n, "parameter": n + ".weight", "rows": [6, 7], "cols": [0, 2]}
                    for n in ("a", "b")],
        "cases": [{"id": f"{split}-{role}", "split": split, "role": role, "group": role,
                   "input_ids": [index if role == "goal" else index + 3, 7], "position": 0,
                   "accepted": [[6 if role == "goal" else 7]], "weight": 1.0}
                  for index, split in enumerate(("fit", "validation", "audit"))
                  for role in ("goal", "retain")],
        "search": {"scales": [1.0], "max_order": 2, "rank": 1, "relative_cutoff": 1e-8},
        "policy": {"min_gain": 0.0, "max_global_regression": 1.0, "max_group_regression": 1.0,
                   "max_case_regression": 0.0, "numeric_tolerance": 1e-6},
        "budget": {"max_forwards": 100, "max_backwards": 10, "max_elements": 4, "max_candidates": 3},
    }


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cooperation_preserves_parent_and_adopts_measured_joint_bytes(monkeypatch, dtype):
    model = TwoPaths(dtype)
    request, usage = station(model, monkeypatch)
    opened = request("open", model="fixture", input_ids=[0])
    first = request("step", **at(opened))
    before = deepcopy(model.state_dict())
    report = request("cooperate", study=study(), **at(first))["cooperation"]
    assert report["status"] == "eligible" and report["selected"]
    assert all(torch.equal(p, before[k]) for k, p in model.state_dict().items())
    assert first["tokens"] == request("status")["tokens"] and first["revision"] == 0
    assert all(p.grad is None for p in model.parameters())
    assert usage["load"] == ["fixture"] and report["counters"]["backwards"] > 0
    assert report["counters"]["factor_reuses"] == 2
    assert report["counters"]["factor_materializations"] == 4  # two trial regions, two verified winner regions
    assert report["report_digest"] == report["proposal"]
    adopted = request("adopt", **at(first), proposal=report["proposal"])
    assert adopted["revision"] == 1 and adopted["position"] == 1
    assert {e["parameter"] for e in adopted["edits"]} == {"a.weight", "b.weight"}
    for mod in (model.a, model.b):
        assert mod.weight[6, 0] > 0 and mod.weight[6, 1] == 0
        assert torch.count_nonzero(mod.weight) == 1
    with pytest.raises(ValueError):
        request("adopt", **at(adopted), proposal=report["proposal"])
    expected = model(torch.tensor([first["tokens"]])).logits[0, -1].tolist()
    following = request("step", **at(adopted), include_logits=True)
    assert following["logits"] == expected and following["token"] == 6
    assert model.calls[-1][1:] == (True, False)


def test_rejected_plan_and_exhausted_budget_preserve_running_kv(monkeypatch):
    model = TwoPaths()
    request, _ = station(model, monkeypatch)
    start = request("open", model="fixture", input_ids=[0])
    first = request("step", **at(start))
    spec = study()
    spec["budget"]["max_forwards"] = 1
    with pytest.raises(ValueError, match="max_forwards"):
        request("cooperate", study=spec, **at(first))
    assert len(model.calls) == 1
    spec = study()
    spec["policy"]["min_gain"] = 1000.0
    report = request("cooperate", study=spec, **at(first))["cooperation"]
    assert report["status"] == "rejected" and report["proposal"] is None
    assert request("step", **at(first))["forward"] == "decode"
    assert torch.count_nonzero(model.a.weight) == 0


def test_tied_and_overlapping_regions_fail_before_forward(monkeypatch):
    model = TwoPaths()
    request, _ = station(model, monkeypatch)
    first = request("open", model="fixture", input_ids=[0])
    spec = study()
    spec["regions"][1]["parameter"] = "a.weight"
    with pytest.raises(ValueError, match="overlap"):
        request("cooperate", study=spec, **at(first))
    model.b.weight = model.a.weight
    with pytest.raises((ValueError, NotImplementedError), match="alias|tied"):
        request("cooperate", study=study(), **at(first))
    assert model.calls == []


def local_measurements(model, spec):
    from atlas_runtime.cooperative_measure import Measurements
    from atlas_runtime.cooperative_regions import resolve_regions
    from atlas_runtime.cooperative_study import Study

    live = SimpleNamespace(model=model, spec="fixture", base_model_digest="fixture", device="cpu",
                           _cache_kwargs=True, forward_calls=0)
    parsed = Study(spec, live)
    return parsed, Measurements(live, parsed, resolve_regions(model, parsed))


@pytest.mark.parametrize("with_reference", [False, True])
def test_restricted_derivative_equals_independent_multistep_autograd_and_shared_prefixes(with_reference):
    model = TwoPaths(dtype=torch.float64)
    with torch.no_grad():
        model.a.weight.copy_(torch.arange(16, dtype=torch.float64).reshape(8, 2) / 9)
    spec = study()
    fit = spec["cases"][0]
    fit.update(input_ids=[0, 1, 3, 4], position=1, accepted=[[4, 6], [4, 7], [7]])
    if with_reference:
        fit["reference_weights"] = [0.1, 0.7, 0.2]
    # A second contribution to the same teacher-forced edges should reuse their actual forward.
    second = dict(fit, id="other-measurement", weight=2.0, accepted=[[4, 5]])
    second.pop("reference_weights", None)
    spec["cases"].append(second)
    parsed, measurements = local_measurements(model, spec)
    fit_panel = parsed.panels["fit"]
    observed, mix = measurements.panel(fit_panel, anchors=True)
    gradient = measurements.fit_gradients(mix)
    assert measurements.counters["forwards"] == 5  # two goal prefixes + anchor, then two shared replays
    assert measurements.counters["backwards"] == 2
    assert measurements.anchors == {"a": [[0.0, 1.0]], "b": [[0.0, 1.0]]}
    model.zero_grad()

    def independent(context, paths, reference):
        logs = []
        for path in paths:
            joined = torch.tensor([context + path])
            logits = model(joined).logits.log_softmax(-1)
            score = sum(logits[0, len(context) + j - 1, token] for j, token in enumerate(path))
            logs.append(score)
        logs = torch.stack(logs)
        if reference is None:
            return -logs.logsumexp(0)
        return -torch.dot(logs, logs.new_tensor(reference))

    a = independent([0, 1], fit["accepted"], fit.get("reference_weights"))
    b = independent([0, 1], second["accepted"], None)
    assert observed[fit["id"]]["loss"] == pytest.approx(a.item(), abs=1e-13)
    (a / 3 + 2 * b / 3).backward()
    for name in ("a", "b"):
        expected = getattr(model, name).weight.grad[6:7, :2]
        torch.testing.assert_close(torch.tensor(gradient[name], dtype=torch.float64), expected)


def test_restricted_vjp_propagates_through_downstream_sites_and_sums_reused_weight_calls():
    class Chain(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(vocab_size=8)
            self.emb = torch.nn.Embedding.from_pretrained(torch.tensor([[.8, .3]] * 8, dtype=torch.float64))
            self.inner = torch.nn.Linear(2, 2, bias=False, dtype=torch.float64)
            self.head = torch.nn.Linear(2, 8, bias=False, dtype=torch.float64)
            with torch.no_grad():
                self.inner.weight.copy_(torch.tensor([[.7, .4], [.2, .6]]))
                self.head.weight.copy_(torch.arange(16).view(8, 2) / 7)

        def forward(self, input_ids, past_key_values=None, use_cache=False):
            x = self.inner(self.emb(input_ids)).relu_()
            return SimpleNamespace(logits=self.head(self.inner(x)))

    model = Chain()
    spec = study()
    spec["regions"] = [
        {"id": "first-row", "parameter": "inner.weight", "rows": [0, 1], "cols": [0, 2]},
        {"id": "other-row", "parameter": "inner.weight", "rows": [1, 2], "cols": [0, 2]},
        {"id": "head-row", "parameter": "head.weight", "rows": [6, 7], "cols": [0, 2]}]
    spec["budget"].update(max_elements=6, max_candidates=6)
    parsed, measurements = local_measurements(model, spec)
    _, mix = measurements.panel(parsed.panels["fit"], anchors=True)
    actual = measurements.fit_gradients(mix)
    loss = -model(torch.tensor([[0]])).logits[0, 0].log_softmax(-1)[6]
    inner, head = torch.autograd.grad(loss, (model.inner.weight, model.head.weight))
    for name, expected in (("first-row", inner[:1]), ("other-row", inner[1:]), ("head-row", head[6:7])):
        torch.testing.assert_close(torch.tensor(actual[name], dtype=torch.float64), expected)
    assert measurements.counters["fit_region_vjp_calls"] == 5
    assert [s["invocation"] for s in measurements.anchor_sources["first-row"]] == [1, 2]


def test_split_leakage_and_reference_mismatch_fail_before_reading_model():
    spec = study()
    spec["cases"][0]["accepted"] = [[1, 6]]
    spec["cases"][2]["input_ids"] = [0, 1]
    spec["cases"][2]["position"] = 1
    model = TwoPaths()
    with pytest.raises(ValueError, match="shared between splits"):
        local_measurements(model, spec)
    spec = study()
    spec["references"] = dict(model="fixture", base_model_digest="other", tokenizer_id="tok",
                              corpus_id="data", corpus_fingerprint="data-digest", stream_sha256="stream",
                              ideal_digest="ideal", ideal_traj_digest="traj")
    with pytest.raises(ValueError, match="identity"):
        local_measurements(model, spec)
    assert not model.calls


def test_partial_transaction_rolls_back_first_region_and_poison_reports_are_explicit(monkeypatch):
    from atlas_runtime import cooperative_regions as blocks
    from atlas_runtime.parameter_edit import ParameterEditRestoreError

    parsed, m = local_measurements(TwoPaths(), study())
    del parsed
    patches = [blocks.materialize(r, [{"u": [1.0], "v": [1.0, 0.0], "coefficient": 1.0}],
                                  1.0, blocks._digest(r.view)) for r in m.regions.values()]
    patches[1].after.fill_(3)
    with pytest.raises(ValueError, match="candidate bytes changed"):
        with blocks.transaction(patches):
            pytest.fail("unexpected write")
    patches[1].after_digest = blocks._digest(patches[1].after)
    with pytest.raises(RuntimeError, match="interrupted"):
        with blocks.transaction(patches):
            assert all(torch.count_nonzero(r.view) > 0 for r in m.regions.values())
            raise RuntimeError("interrupted evaluation")
    assert all(torch.count_nonzero(r.view) == 0 for r in m.regions.values())

    actual_digest = blocks._digest
    with pytest.raises(ParameterEditRestoreError, match="could not restore"):
        with blocks.transaction(patches):
            monkeypatch.setattr(blocks, "_digest", lambda tensor: "changed")
    assert all(actual_digest(p.region.view) == p.before_digest for p in patches)


def test_pending_is_discarded_when_generation_advances_and_audit_cannot_pick_fallback(monkeypatch):
    model = TwoPaths()
    request, _ = station(model, monkeypatch)
    opened = request("open", model="fixture", input_ids=[0])
    eligible = request("cooperate", study=study(), **at(opened))["cooperation"]
    advanced = request("step", **at(opened))
    with pytest.raises(ValueError, match="eligible proposal"):
        request("adopt", proposal=eligible["proposal"], **at(advanced))
    veto = study()
    veto["cases"][4]["accepted"] = [[0]]
    rejected = request("cooperate", study=veto, **at(advanced))["cooperation"]
    assert rejected["validation"]["selected"] is not None
    assert rejected["audit"]["selected"] is None
    assert rejected["proposal"] is None and rejected["selected"] is None
    assert set(rejected["observations"]["audit"]) == {"base", rejected["validation"]["selected"]}
    assert torch.count_nonzero(model.a.weight) == 0 and torch.count_nonzero(model.b.weight) == 0


def test_original_validation_band_vetoes_accumulated_small_regressions(monkeypatch):
    model = TwoPaths()
    with torch.no_grad():
        model.emb.weight[4].copy_(model.emb.weight[1])
    request, _ = station(model, monkeypatch)
    state = request("open", model="fixture", input_ids=[0])
    spec = study()
    spec.update(lineage="continual", origin_revision=0)
    spec["cases"] = [c for c in spec["cases"] if c["split"] != "audit"]
    spec["policy"]["max_case_regression"] = 0.3
    first = request("cooperate", study=spec, **at(state))["cooperation"]
    assert first["status"] == "eligible"
    changed = request("adopt", **at(state), proposal=first["proposal"])
    second = request("cooperate", study=spec, **at(changed))["cooperation"]
    assert second["validation"]["selected"] is not None
    assert second["status"] == "rejected" and second["original_validation"]["selected"] is None
    assert second["measurements"]["original_validation"]["baseline"] == first["measurements"]["validation"]["baseline"]
    assert request("status")["revision"] == 1


def test_opened_audit_is_sealed_after_failed_audit_and_wrong_origin_is_rejected(monkeypatch):
    model = TwoPaths()
    request, _ = station(model, monkeypatch)
    state = request("open", model="fixture", input_ids=[0])
    spec = study()
    spec.update(lineage="sealed", origin_revision=0)
    spec["cases"][4]["accepted"] = [[0]]
    veto = request("cooperate", study=spec, **at(state))["cooperation"]
    assert veto["status"] == "rejected" and veto["audit"] is not None
    calls = len(model.calls)
    with pytest.raises(ValueError, match="exposed teacher-forced edge"):
        request("cooperate", study=spec, **at(state))
    spec["cases"][0], spec["cases"][4] = (
        dict(spec["cases"][4], split="fit"), dict(spec["cases"][0], split="audit"))
    with pytest.raises(ValueError, match="opened audit"):
        request("cooperate", study=spec, **at(state))
    assert len(model.calls) == calls
    spec.update(lineage="unknown", origin_revision=1)
    with pytest.raises(ValueError, match="unknown lineage"):
        request("cooperate", study=spec, **at(state))


def test_declared_pure_component_can_produce_directions_but_effectful_provider_is_blocked(tmp_path, monkeypatch):
    input_type = "atlas.cooperative_direction_request/1"
    definition = {"schema": "atlas.component_definition/1", "id": "local.measured_direction", "version": "1",
                  "inputs": [{"name": "request", "schema": input_type, "description": "observed gradient",
                              "required": True}],
                  "steps": [{"id": "factor", "operation": "recursion.edit_direction", "inputs": {
                      "request": {"kind": "named", "name": "request", "schema": input_type}}}],
                  "outputs": ["factor"], "typed_output": {"step": "factor", "schema": "atlas.cooperative_direction/1"}}
    (tmp_path / "direction.json").write_text(json.dumps(definition), encoding="utf8")
    monkeypatch.setenv("ATLAS_COMPOSITIONS", str(tmp_path))
    model = TwoPaths()
    request, _ = station(model, monkeypatch)
    state = request("open", model="fixture", input_ids=[0])
    spec = study()
    spec["search"]["direction_operation"] = definition["id"]
    actual = request("cooperate", study=spec, **at(state))["cooperation"]
    assert actual["status"] == "eligible"
    assert all(s["operation"] == definition["id"] for s in actual["directions"].values())
    assert all(s["producer_provenance"]["invocation_guard"] == worker_protocol_format("pure_contracts")
               for s in actual["directions"].values())
    spec["search"]["direction_operation"] = "model.edit"
    with pytest.raises(ValueError, match="model.edit"):
        request("cooperate", study=spec, **at(state))
    assert torch.count_nonzero(model.a.weight) == 0


def test_reference_study_requires_strong_original_fingerprint(monkeypatch):
    model = TwoPaths()
    request, _ = station(model, monkeypatch)
    legacy = request("open", model="fixture", input_ids=[0])
    spec = study()
    spec["references"] = dict(model="fixture", base_model_digest=legacy["base_model_digest"], tokenizer_id="tok",
                              corpus_id="data", corpus_fingerprint="data-digest", stream_sha256="stream",
                              ideal_digest="ideal", ideal_traj_digest="traj")
    with pytest.raises(ValueError, match="full fingerprint"):
        request("cooperate", study=spec, **at(legacy))
    request("close", **at(legacy))
    strong = request("open", model="fixture", input_ids=[0], fingerprint_chunk_bytes=32)
    assert strong["weight_digest_kind"] == "torch_state_sha256"
    spec["references"]["base_model_digest"] = strong["base_model_digest"]
    report = request("cooperate", study=spec, **at(strong))["cooperation"]
    assert report["provenance"]["references"] == spec["references"]
    assert report["provenance"]["weight_digest_kind"] == "torch_state_sha256"


def test_stochastic_forward_does_not_change_the_resident_generator_state():
    from atlas_runtime.cooperative_measure import isolate_torch_rng
    model = TwoPaths()
    before = torch.get_rng_state()
    with pytest.raises(NotImplementedError, match="stochastic"):
        with isolate_torch_rng(model):
            torch.rand(2)
    assert torch.equal(torch.get_rng_state(), before)
