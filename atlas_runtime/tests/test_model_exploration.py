import itertools
import math
from types import SimpleNamespace

import pytest
import torch

from atlas_runtime.adapters.executable import PolynomialModel
from atlas_runtime.model_exploration import explore
from atlas_runtime.specimens.active import Surface, research
from atlas_runtime.specimens.history import exchange
from atlas_runtime.specimens.surfaces import discover


def test_explanations_are_proposed_before_measurement():
    axes = ("west", "east", "high", "low")
    def observation(active):
        return (1 + 4 * ("east" in active) - 7 * set(("west", "high", "low")).issubset(active),)
    report = research(Surface(axes, observation, {}), 18)
    assert report["all_corners_measured"] and report["exhaustive"] and report["reference_after_change"]
    rivals = [r for r in report["trials"] if r["reason"] == "disagreement"]
    assert rivals and any(f["max_abs_error"] > 0 for r in rivals for f in r["forecasts"])
    fitted = PolynomialModel(report["specimen"])
    for count in range(len(axes)+1):
        for point in itertools.combinations(axes, count):
            assert fitted.forward(point) == observation(point)


def test_interior_falsifies_a_specimen_exact_on_every_corner():
    axes = ("x", "y")
    def underlying(p):
        x, y = p.get("x", 0), p.get("y", 0)
        return (16*x*(1-x)*y*(1-y),)
    surface = Surface(axes, lambda active: underlying(dict.fromkeys(active, 1)), {},
                      continuous=axes, observe_levels=underlying)
    report = research(surface, 24, seed=41)
    assert report["all_corners_measured"] and not report["exhaustive"]
    assert all(row["observed"] == [0.] for row in report["trials"])
    assert report["interior_trials"][0]["prediction"] == [0.]
    assert report["interior_trials"][0]["observed"] == [1.]
    assert report["audit"]["within_tolerance"]
    seen = {tuple(row["levels"]) for row in report["interior_trials"]}
    assert all(tuple(a["levels"]) not in seen for a in report["audit"]["trials"])
    fitted = PolynomialModel(report["specimen"])
    assert fitted.forward({"x": .21, "y": .73}) == pytest.approx(underlying({"x": .21, "y": .73}))


def test_an_independent_audit_can_refute_the_fitted_model():
    def nonlinear(p):
        return (math.sin(7*p.get("signal", 0)),)
    surf = Surface(("signal",), lambda a: nonlinear(dict.fromkeys(a, 1)), {}, continuous=("signal",),
                   observe_levels=nonlinear)
    report = research(surf, 7, seed=41)
    assert report["audit"]["within_tolerance"] is False
    fit = PolynomialModel(report["specimen"])
    for row in report["audit"]["trials"]:
        assert list(fit.forward(dict(zip(surf.axes, row["levels"])))) == row["prediction"]


def test_history_dependent_reference_changes_the_method_and_respects_budget():
    visits = []
    def observe(keys):
        visits.append(list(keys))
        return (int(any("change" in xs for xs in visits)),)
    report = research(Surface(("change",), observe, {}), 8)
    assert not report["reference_reproduced"] and report["reference_after_change"] is False
    assert "specimen" not in report
    assert len(visits) == 8 and len(report["reference_trajectory"]) == 4


def test_transfer_rechecks_an_interaction_under_new_argument_names(tmp_path):
    db = tmp_path / "methods.sqlite3"
    a = Surface(("x0", "x1"), lambda _: (0.,), {}, frame="two switches", coordinate_ids={"x0":"0", "x1":"1"})
    b = Surface(("a", "b"), lambda keys: (len(keys),), {}, frame=a.frame, coordinate_ids={"a":"0", "b":"1"})
    exchange(db, "first", "first-file", a, {("x0","x1"):True})
    exchange(db, "same-source", "first-file", a, {("x0","x1"):True})
    hints = exchange(db, "second", "new-file", b)
    assert len(hints) == 1 and hints[0]["tested_locators"] == 1
    result = research(b, 7, hints=hints)
    assert result["tested_hint"]["present"] is False and result["tested_hint"]["coefficient"] == [0.]
    exchange(db, "second", "new-file", b, {("a","b"):False})
    next_hints = exchange(db, "third", "third-file", a)
    assert next_hints[0]["tested_locators"] == 2 and next_hints[0]["positive_locators"] == 1


def test_extension_failure_does_not_consume_model_observations():
    def broken(axes, observations):
        raise ValueError("new hypothesis cannot read this output")
    s = Surface(("a","b","c"), lambda a: (len(a),), {})
    result = research(s, 10, hypotheses=[broken])
    assert result["exhaustive"]
    assert "new hypothesis" in result["hypothesis_errors"][0]["error"]


def test_an_external_surface_without_a_counter_cannot_certify_zero_forwards(monkeypatch):
    from python.worker_op_explore_model import op_explore_model
    import atlas_runtime.model_exploration as exploration

    report = {"observation_target": "model", "model_forward_calls": 0}
    surface = Surface(("x",), lambda active: (len(active),), {})
    exploration._measure(report, surface, {"id":"custom", "model":"external"}, {}, 5)
    assert report["model_forward_calls_complete"] is False
    monkeypatch.setattr(exploration, "explore", lambda *args: report)
    done = op_explore_model(SimpleNamespace(device="cpu"), {})[0]["done"]
    assert done["n_rows"] > 0 and "n_forward" not in done


class ProbeWorker:
    device = "cpu"

    def load(self, spec):
        from atlas_runtime.adapters import load
        return load(spec, device=self.device)

    def unload(self, spec):
        pass


def test_partial_shards_are_measured_and_an_unknown_graph_stays_unknown(tmp_path):
    from safetensors.torch import save_file
    import json
    save_file({"kernel":torch.tensor([[1., 2.], [3., 4.]])}, str(tmp_path / "existing.shard"))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map":{
        "kernel":"existing.shard", "absent":"missing.shard"}}))
    report = explore(ProbeWorker(), dict(id="partial", model=str(tmp_path), trials=12))
    assert report["observation_target"] == "stored_matrix_block" and report["model_forward_calls"] == 0
    assert report["weights"]["missing_shards"] == ["missing.shard"]
    assert PolynomialModel(report["experiment"]["specimen"]).forward(["column[1]"]) == (2., 4.)
    blob = tmp_path / "unreadable"
    blob.write_bytes(b"no callable or numeric model supplied")
    report = explore(ProbeWorker(), dict(id="opaque", model=str(blob), trials=12))
    assert report["access"]["status"] == "no_adapter" and not report.get("experiment")
    assert report["artifact"]["size_bytes"] == blob.stat().st_size


def test_equal_symbols_are_observed_without_a_numeric_output():
    class Labels:
        def forward(self, signal):
            return "even" if sum(signal) % 2 == 0 else "odd"
    obj = Labels()
    surface = discover(SimpleNamespace(model=obj, forward=obj.forward), {"inputs":[{"signal":[0,0]}, {"signal":[1,1]}]}, "cpu")
    report = research(surface, 6)
    assert report["specimen"]["readout"]["quantity"] == "equality with the first observed symbol"
    assert PolynomialModel(report["specimen"]).forward(["signal[0]"]) == (0.,)


def test_discrete_holdout_is_selected_before_fitting_and_survives_reloading(tmp_path):
    from atlas_runtime.model_exploration import _save
    from atlas_runtime.specimens.replay import verify

    axes = tuple("abcdef")
    surface = Surface(axes, lambda a: (len(a)**2,), {})
    report = research(surface, 10, max_axes=6)
    audit = report["audit"]["trials"]
    fit = {tuple(r["changed"]) for r in report["trials"]}
    assert audit and all(tuple(r["changed"]) not in fit for r in audit)
    assert len(report["trials"]) + len(audit) == 10
    replay = verify(_save(tmp_path, report["specimen"]), report)
    assert replay["consistent"] and replay["frozen_forecasts"] == len(audit)


def test_rounding_two_bf16_values_does_not_produce_a_fake_independent_audit():
    model = torch.nn.Identity()
    lo = torch.tensor([1.], dtype=torch.bfloat16)
    hi = torch.nextafter(lo, torch.full_like(lo, 2.))
    surface = discover(SimpleNamespace(model=model), {}, "cpu", pair=({"input":lo}, {"input":hi}, "two bf16 values"))
    report = research(surface, 12)
    assert report["all_corners_measured"]
    assert not report["audit"]["trials"] and report["audit"]["within_tolerance"] is None
    assert "distinct" in report["audit"]["sampling_note"]


def test_unseen_graph_without_examples_recovers_from_an_actual_input_error(tmp_path):
    from examples.autonomous_models import WithoutExamples
    path = tmp_path / "anonymous"
    torch.jit.save(torch.jit.script(WithoutExamples()), str(path))
    r = explore(ProbeWorker(), dict(id="repair", model=str(path), trials=16, specimen_dir=tmp_path / "fits"))
    assert r["observation_target"] == "model" and r["access"]["adapter"] == "torchscript"
    rejected, accepted = r["input_search"][:2]
    assert "error" in rejected and accepted["reason"] == "prior index error" and accepted["accepted"]
    assert r["replay"]["consistent"] and 2 < r["model_forward_calls"] <= 16


@pytest.mark.parametrize("value", [torch.tensor(3), torch.tensor([2, 4, -1]), torch.arange(8).reshape(2, 2, 2)])
def test_weight_only_probe_can_work_with_scalar_vector_and_unfamiliar_ranks(tmp_path, value):
    from safetensors.torch import save_file
    p = tmp_path / "opaque-weights"
    save_file({"probe": value}, str(p))
    r = explore(ProbeWorker(), dict(id="weights", model=str(p), trials=12))
    assert r["observation_target"] == "stored_matrix_block" and r["model_forward_calls"] == 0
    assert r["experiment"]["specimen"]["reference"]["shape"] == list(value.shape)


def test_hf_encoder_is_reloaded_with_its_declared_head(tmp_path):
    from transformers import BertConfig, BertModel
    from atlas_runtime import adapters
    cfg = BertConfig(vocab_size=24, hidden_size=12, intermediate_size=16,
                     num_attention_heads=3, num_hidden_layers=1)
    model = BertModel(cfg).eval()
    model.save_pretrained(tmp_path)
    loaded = adapters.load(str(tmp_path), device="cpu")
    assert type(loaded.model) is BertModel
    assert not loaded.manifest["capabilities"]["has_lm_head"]
    assert "lm_head" not in loaded.manifest["roles"]
    assert loaded.manifest["capabilities"]["supports_kv_cache"] is None
    assert loaded.model.state_dict().keys() == model.state_dict().keys()
    assert all(torch.equal(t, model.state_dict()[k]) for k, t in loaded.model.state_dict().items())
    standard = BertModel.from_pretrained(tmp_path).eval()
    inputs = torch.tensor([[1, 7]])
    with torch.inference_mode():
        assert torch.equal(loaded.model(inputs).last_hidden_state, standard(inputs).last_hidden_state)


def test_output_role_uses_the_model_declaration_over_a_coincidental_shape():
    from atlas_runtime.declaration import declare

    class Custom(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(vocab_size=4)
            self.incidental = torch.nn.Linear(3, 4)
            self.readout = torch.nn.Sequential(torch.nn.Linear(3, 4))

        def get_output_embeddings(self):
            return self.readout

    manifest = declare(Custom())
    assert manifest["roles"]["lm_head"] == ["readout"]
    assert manifest["capabilities"]["has_lm_head"]


@pytest.mark.parametrize("classifier", [False, True])
def test_missing_architecture_is_resolved_from_stored_tensor_shapes(tmp_path, classifier):
    import json
    from transformers import BertConfig, BertModel, BertForSequenceClassification
    from atlas_runtime import adapters

    config = BertConfig(vocab_size=23, hidden_size=12, intermediate_size=16,
                        num_hidden_layers=1, num_attention_heads=3, num_labels=3)
    kind = BertForSequenceClassification if classifier else BertModel
    original = kind(config).eval()
    original.save_pretrained(tmp_path)
    path = tmp_path / "config.json"
    metadata = json.loads(path.read_bytes())
    metadata.pop("architectures")
    path.write_text(json.dumps(metadata))
    loaded = adapters.load(str(tmp_path), device="cpu")
    assert type(loaded.model) is kind
    standard = kind.from_pretrained(tmp_path).eval()
    inputs = torch.tensor([[2, 7]])
    with torch.inference_mode():
        assert torch.equal(loaded.model(inputs)[0], standard(inputs)[0])


def test_identical_weight_layouts_leave_the_graph_undetermined(tmp_path):
    import json
    from transformers import BertConfig, BertForMaskedLM

    config = BertConfig(vocab_size=23, hidden_size=12, intermediate_size=16,
                        num_hidden_layers=1, num_attention_heads=3)
    BertForMaskedLM(config).save_pretrained(tmp_path)
    path = tmp_path / "config.json"
    metadata = json.loads(path.read_bytes())
    metadata.pop("architectures")
    path.write_text(json.dumps(metadata))
    result = explore(ProbeWorker(), dict(id="two-graphs", model=str(tmp_path), trials=7))
    reason = result["access"]["reason"]
    assert "BertForMaskedLM" in reason and "BertLMHeadModel" in reason
    assert result["observation_target"] == "stored_matrix_block" and result["model_forward_calls"] == 0


def test_unreadable_output_triggers_an_actual_module_read_and_detaches_hooks(monkeypatch, tmp_path):
    from atlas_runtime import adapters
    from atlas_runtime.adapters.base import Loaded
    class Hidden(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.shared = torch.nn.Identity()
            self.calls = 0
        def forward(self, signal):
            self.calls += 1
            self.shared(self.shared(signal) + 1)
    model = Hidden()
    obj = Loaded(model, meta={"device":"cpu"})
    monkeypatch.setattr(adapters, "adapter_for", lambda s: SimpleNamespace(
        location="", status="resolved", adapter=SimpleNamespace(name="fresh")))
    worker = SimpleNamespace(device="cpu", load=lambda s: obj, unload=lambda s: None)
    report = explore(worker, dict(id="internal", model="unknown-probe", trials=12,
                     experiment={"inputs":[{"signal":[0.]},{"signal":[1.]}]}))
    assert report["observation_target"] == "module_output"
    assert len(report["unavailable_readouts"][0]["trials"]) == 1
    boundary = report["experiment"]["specimen"]["reference"]["module"]
    assert boundary["selected"] == "shared" and boundary["reference_visits"]["shared"] == 2
    assert report["model_forward_calls"] == model.calls <= 12 and not model.shared._forward_hooks


def test_more_measurements_do_not_force_high_degree_interpolation():
    def response(p):
        return (math.sin(7*p.get("x", 0)),)
    surface = Surface(("x",), lambda a: response(dict.fromkeys(a, 1)), {}, continuous=("x",), observe_levels=response)
    r = research(surface, 100)
    assert r["audit"]["within_tolerance"] and r["audit"]["max_abs_error"] <= r["tolerance"]
    assert r["specimen"]["basis"] == "endpoint_chebyshev"
    assert len(r["interior_trials"]) > 70
    assert sum(bool(q.get("revised")) for q in r["interior_trials"]) < len(r["interior_trials"]) // 2
