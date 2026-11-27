"""Regression witnesses for observations shared within a real module invocation."""
from base64 import b64decode
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("forward_observe_worker", ROOT / "python" / "atlas_worker.py")
worker_module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(worker_module)


class Stage(nn.Module):
    def forward(self, bundle, *, other):
        return {"result": (bundle["x"] + other,)}


class MutatingModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.mixer = Stage()
        self.alias = self.mixer
        self.calls = 0

    def forward(self, bundle, *, other):
        self.calls += 1
        first = self.mixer(bundle, other=other)["result"][0]
        second = self.alias({"x": first}, other=other)["result"][0]
        first.add_(100)
        other.add_(500)
        return SimpleNamespace(result={"pair": [first, second]})


def worker(model):
    station = worker_module.Worker(SimpleNamespace(device="cpu", cut=0, n=1, rows="", rowset="test-rows", snapshot_id=""))
    station.load = lambda spec, adapter="": SimpleNamespace(model=model, manifest={"weight_hash": "test weights"}, meta={})
    return station


def tagged(values, dtype="float64"):
    return {"$tensor": {"dtype": dtype, "values": values}}


def request(consumers, **options):
    return {"op": "forward_observe", "model": "test", "args": [{"x": tagged([[1.0, 2.0]])}],
            "kwargs": {"other": tagged([[2.0 ** -40, 3.0]])}, "consumers": consumers, **options}


def run(station, call):
    done = station.handle(call)[-1]["done"]
    return done, done["output"]["value"]


def test_hook_time_reads_survive_mutation_and_share_physical_visits():
    model = MutatingModel().eval()
    station = worker(model)
    address = {"module": "mixer", "path": ["result", 0]}
    done, report = run(station, request({
        "one": {**address, "retain": "values"},
        "same": {**address, "module": "alias", "retain": "bytes", "summary": ["shape", "rank", "numel"]},
        "replayed": {**address, "visit": 2, "retain": "values"},
        "argument": {"module": "mixer", "source": "input", "path": ["kwargs", "other"], "retain": "values"},
        "root": {"path": ["result", "pair", 0], "retain": "values"},
        "unknown": {"module": "missing-layer"},
        "absent": {**address, "visit": 3},
        "unavailable": {"path": ["result", "missing"]},
    }, max_retained_bytes=64))
    assert done["n_forward"] == model.calls == 1
    assert done["n_errors"] == 3
    values = report["consumers"]
    assert values["one"]["values"] == [[1 + 2 ** -40, 5.0]]
    assert values["same"]["observation"] == "one"
    exact = b64decode(values["same"]["bytes"]["data_base64"])
    assert exact == torch.tensor(values["one"]["values"], dtype=torch.float64).numpy().tobytes()
    assert values["same"]["summary"]["shape"]["value"] == [1, 2]
    assert values["same"]["summary"]["rank"]["value"] == 2
    assert values["same"]["summary"]["numel"]["value"] == 2
    assert values["replayed"]["values"] == [[1 + 2 ** -39, 8.0]]
    assert values["argument"]["values"] == [[2 ** -40, 3.0]]
    assert values["root"]["values"] == [[101 + 2 ** -40, 105.0]]
    for name in ("unknown", "absent", "unavailable"):
        assert values[name]["status"] == "missing" and "values" not in values[name]
    assert report["retained_tensor_bytes"] == 64
    assert report["hook_registrations"] == 2
    assert report["tensor_reads"] == 4
    assert not model.mixer._forward_hooks and not model.mixer._forward_pre_hooks


def test_projection_runs_once_and_cannot_mutate_tensor_or_options(monkeypatch):
    from atlas_runtime import forward_projections

    calls = []

    def project(tensor, options):
        calls.append(tensor.dtype)
        return tensor.add_(options.pop("offset"))[0, 0].item()

    monkeypatch.setattr(forward_projections, "resolve", lambda name: project)
    model = MutatingModel().eval()
    address = {"module": "mixer", "path": ["result", 0], "project": {"name": "planted", "options": {"offset": 40}}}
    done, report = run(worker(model), request({"one": address, "two": address,
                                              "ordinary": {"path": ["result", "pair", 1], "retain": "values"}},
                                             max_retained_bytes=16))
    assert done["n_forward"] == model.calls == 1
    assert report["projection_calls"] == len(calls) == 1
    assert report["consumers"]["one"]["projection"] == 41 + 2 ** -40
    assert report["consumers"]["two"]["projection"] == 41 + 2 ** -40
    assert report["consumers"]["ordinary"]["values"] == [[1 + 2 ** -39, 8.0]]
    assert report["retained_tensor_bytes"] == 16


def test_declined_payload_does_not_spend_budget_or_remove_summary():
    model = MutatingModel().eval()
    address = {"module": "mixer", "path": ["result", 0]}
    done, report = run(worker(model), request({
        "large": {**address, "retain": "values", "summary": ["numel"]},
        "one": {**address, "selectors": [{"axis": -1, "index": {"at": 0}}], "retain": "values"},
    }, max_retained_bytes=8))
    first = report["consumers"]["large"]
    assert first["status"] == "partial" and first["retention_status"]["status"] == "budget_exceeded"
    assert first["summary"]["numel"]["value"] == 2 and "values" not in first
    assert report["consumers"]["one"]["values"] == [[1 + 2 ** -40]]
    assert report["retained_tensor_bytes"] == 8 and done["n_forward"] == 1


def test_nonfinite_and_bfloat16_are_preserved_in_bytes_and_safetensors(tmp_path):
    from safetensors.torch import load_file

    class BFloat(nn.Module):
        def forward(self):
            # Specific NaN payload, negative zero and 1.0 in BF16 storage.
            return torch.tensor([0x7FC3, -32768, 0x3F80], dtype=torch.int16).view(torch.bfloat16)

    path = tmp_path / "actual.safetensors"
    done, report = run(worker(BFloat()), {"op": "forward_observe", "model": "test", "consumers": {
        "inline": {"retain": "values"}, "bytes": {"retain": "bytes"},
        "artifact": {"retain": "safetensors", "name": "key"}}, "max_retained_bytes": 6, "safetensors": str(path)})
    values = report["consumers"]
    exact = b"\xc3\x7f\x00\x80\x80\x3f"
    assert done["n_forward"] == 1 and values["inline"]["status"] == "partial"
    assert values["bytes"]["dtype"] == "torch.bfloat16" and "values" not in values["inline"]
    assert b64decode(values["bytes"]["bytes"]["data_base64"]) == exact
    assert report["safetensors"]["names"] == ["key"]
    assert load_file(path)["key"].view(torch.uint8).numpy().tobytes() == exact
    assert report["retained_tensor_bytes"] == 6


def test_error_during_forward_unregisters_hooks():
    class Broken(MutatingModel):
        def forward(self, bundle, *, other):
            self.mixer(bundle, other=other)
            raise RuntimeError("planted failure")

    model = Broken()
    with pytest.raises(RuntimeError, match="planted failure"):
        run(worker(model), request({"value": {"module": "mixer", "path": ["result", 0]}}))
    assert not model.mixer._forward_hooks and not model.mixer._forward_pre_hooks


class PureScaled(nn.Module):
    atlas_forward_cache_contract = {"pure": True, "revision": "test-scale/1"}

    def __init__(self):
        super().__init__()
        self.register_buffer("scale", torch.tensor(2, dtype=torch.float64))
        self.calls = 0

    def forward(self, input_ids):
        self.calls += 1
        return {"value": input_ids * self.scale, "input": input_ids}


def test_cache_reuses_native_bits_and_reframes_saved_destination(tmp_path):
    from safetensors.torch import load_file

    model = PureScaled().eval()
    station = worker(model)
    base = {"op": "forward_observe", "model": "test", "input_ids": [5, 11], "max_retained_bytes": 16,
            "cache": {"root": str(tmp_path / "cache"), "max_bytes": 4096}}
    cold, first = run(station, {**base, "safetensors": str(tmp_path / "first.safetensors"), "consumers": {
        "raw": {"path": ["value"], "retain": "bytes"},
        "saved": {"path": ["value"], "retain": "safetensors", "name": "a"},
    }})
    warm, second = run(station, {**base, "safetensors": str(tmp_path / "second.safetensors"), "consumers": {
        "equal_raw": {"path": ["value"], "retain": "bytes"},
        "equal_saved": {"path": ["value"], "retain": "safetensors", "name": "b"},
    }})
    assert [cold["n_forward"], warm["n_forward"], model.calls] == [1, 0, 1]
    assert first["cache"]["status"] == "miss" and first["cache"]["writes"] == 1
    assert second["cache"]["status"] == "hit" and second["cache"]["hits"] == 1
    assert first["consumers"]["raw"]["bytes"] == second["consumers"]["equal_raw"]["bytes"]
    assert second["consumers"]["equal_saved"]["origin"] == "cache"
    assert torch.equal(load_file(tmp_path / "first.safetensors")["a"],
                       load_file(tmp_path / "second.safetensors")["b"])
    model.scale.mul_(2)
    changed, third = run(station, {**base, "safetensors": str(tmp_path / "changed.safetensors"), "consumers": {
        "raw": {"path": ["value"], "retain": "bytes"},
        "saved": {"path": ["value"], "retain": "safetensors", "name": "a"},
    }})
    assert changed["n_forward"] == 1 and model.calls == 2
    assert third["consumers"]["raw"]["bytes"]["sha256"] != first["consumers"]["raw"]["bytes"]["sha256"]


def test_partial_metadata_hit_skips_only_the_already_measured_selection(tmp_path):
    model = PureScaled().eval()
    station = worker(model)
    base = {"op": "forward_observe", "model": "test", "input_ids": [5, 11], "cache": {"root": str(tmp_path)}}
    request = {"value": {"path": ["value"], "summary": ["shape"]}}
    first, _ = run(station, {**base, "consumers": request})
    next_run, result = run(station, {**base, "consumers": {**request, "ids": {"path": ["input"]}}})
    assert first["n_forward"] == next_run["n_forward"] == 1 and model.calls == 2
    assert result["cache"]["status"] == "partial" and result["tensor_reads"] == 1
    assert result["consumers"]["value"]["origin"] == "cache"
    assert result["consumers"]["ids"]["origin"] == "forward"


def test_new_product_reuses_exact_values_or_needs_one_forward(tmp_path, monkeypatch):
    from atlas_runtime import forward_projections

    def project(tensor, options):
        return tensor[0].clone().numpy().tolist()

    project.cache_revision = "test-pure/1"
    monkeypatch.setattr(forward_projections, "resolve", lambda name: project)
    model = PureScaled().eval()
    station = worker(model)
    base = {"op": "forward_observe", "model": "test", "input_ids": [5, 11],
            "cache": {"root": str(tmp_path / "cache")}}
    selection = {"path": ["value"]}
    first, _ = run(station, {**base, "consumers": {"shape": {**selection, "summary": ["shape"]}}})
    missing, second = run(station, {**base, "max_retained_bytes": 16, "consumers": {
        "both": {**selection, "summary": ["shape", "rank"], "retain": "values"},
    }})
    recovered, third = run(station, {**base, "consumers": {
        "third": {**selection, "summary": ["shape", "rank", "numel"], "project": {"name": "first"}},
    }})
    assert [first["n_forward"], missing["n_forward"], recovered["n_forward"], model.calls] == [1, 1, 0, 2]
    assert second["consumers"]["both"]["summary"]["shape"]["origin"] == "cache"
    assert second["consumers"]["both"]["summary"]["rank"]["origin"] == "forward"
    assert second["consumers"]["both"]["values"] == [[10.0, 22.0]]
    entry = third["consumers"]["third"]
    assert entry["summary"]["shape"]["origin"] == entry["summary"]["rank"]["origin"] == "cache"
    assert entry["summary"]["numel"]["value"] == 2 and entry["summary"]["numel"]["origin"] == "retained"
    assert entry["projection"] == [10.0, 22.0] and entry["projection_origin"] == "retained"
    assert third["tensor_reads"] == 0 and third["projection_calls"] == 1
    assert third["cache"]["replayed_from_values"] == 1


def test_uncertified_projector_runs_again_even_with_exact_source_bits(tmp_path, monkeypatch):
    from atlas_runtime import forward_projections

    calls = []

    def project(tensor, options):
        calls.append(tensor.dtype)
        return len(calls)

    monkeypatch.setattr(forward_projections, "resolve", lambda name: project)
    model = PureScaled().eval()
    station = worker(model)
    base = {"op": "forward_observe", "model": "test", "input_ids": [5, 11], "max_retained_bytes": 16,
            "cache": {"root": str(tmp_path / "cache")}, "consumers": {"dynamic": {
                "path": ["value"], "retain": "bytes", "project": {"name": "side_effect"}}}}
    first, a = run(station, base)
    second, b = run(station, base)
    assert [first["n_forward"], second["n_forward"], model.calls] == [1, 1, 2]
    assert a["consumers"]["dynamic"]["projection"] == 1 and b["consumers"]["dynamic"]["projection"] == 2


def test_summary_response_does_not_retain_formula_inputs(monkeypatch):
    from atlas_runtime import ir_fold

    def fold(values, names):
        assert values.dtype.name == "float64" and values[0, 0] == 1 + 2**-40
        return {"mean": {"value": 3.0, "formula": "atlas.estimator_mean", "unit": "scalar", "derivation": {
            "method": "estimate", "inputs": [{"value": values.tolist()}], "provenance": {"evaluator": "atlas.internal"}}}}

    monkeypatch.setattr(ir_fold, "fold_tensor", fold)
    _, report = run(worker(MutatingModel()), request({
        "summary": {"module": "mixer", "path": ["result", 0], "summary": ["mean"]},
    }))
    entry = report["consumers"]["summary"]
    assert entry["summary"]["mean"]["derivation"] == {"method": "estimate", "provenance": {"evaluator": "atlas.internal"}}
    assert "values" not in entry and report["retained_tensor_bytes"] == 0


def test_equal_compact_observations_cannot_supply_an_unmeasured_norm(tmp_path):
    model = PureScaled().eval()
    station = worker(model)
    base = {"op": "forward_observe", "model": "test", "cache": {"root": str(tmp_path)}}
    means = []
    norms = []
    for ids in ([1, 3], [2, 2]):
        seen, compact = run(station, {**base, "input_ids": ids, "consumers": {
            "v": {"path": ["value"], "summary": ["shape", "mean"]}},
        })
        recalculated, extended = run(station, {**base, "input_ids": ids, "consumers": {
            "v": {"path": ["value"], "summary": ["shape", "mean", "norm"]}},
        })
        assert seen["n_forward"] == recalculated["n_forward"] == 1
        assert compact["retained_tensor_bytes"] == extended["retained_tensor_bytes"] == 0
        summary = extended["consumers"]["v"]["summary"]
        assert summary["mean"]["origin"] == "cache" and summary["norm"]["origin"] == "forward"
        means.append(summary["mean"]["value"])
        norms.append(summary["norm"]["value"])
    assert means == [4.0, 4.0]
    assert norms == pytest.approx([40**0.5, 32**0.5])
    assert model.calls == 4


def test_callable_adapter_output_can_be_a_numpy_tensor():
    import numpy as np

    class Adapter:
        def forward(self):
            return {"image": np.asarray([8.125, 1 + 2**-40], dtype=np.float64)[::-1]}

    done, report = run(worker(Adapter()), {"op": "forward_observe", "model": "test", "max_retained_bytes": 16,
                                           "consumers": {"array": {"path": ["image"], "retain": "values"}}})
    assert done["n_forward"] == 1
    assert report["consumers"]["array"]["values"] == [1 + 2**-40, 8.125]


class LegacyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.mixer = nn.Identity()
        self.calls = 0

    def forward(self, input_ids):
        self.calls += 1
        value = self.mixer(input_ids.to(torch.float64).unsqueeze(-1))
        return SimpleNamespace(logits=value + 2 ** -40)


def test_capture_attachment_preserves_pre_edit_tap_and_reads_post_edit_forward():
    model = LegacyModel().eval()
    station = worker(model)
    declaration = {"schema": "atlas.capture.taps/1", "taps": [{
        "id": "before", "tensor": "activation:mixer", "selectors": [{"axis": -1, "index": {"at": 0}}],
        "when": {"event": "forward", "phase": "before"}, "payload": {"mode": "summary", "max_bytes": 0},
        "summary": ["mean"], "meta": {},
    }], "interventions": [{"id": "zero", "target": "before", "kind": "zero", "order": 0, "meta": {}}]}
    req = {"op": "capture", "model": "test", "input_ids": [5, 11], "declaration": declaration}
    old = station.handle(req)
    attachment = {"max_retained_bytes": 32, "consumers": {
        "root": {"path": ["logits"], "retain": "values"},
        "downstream": {"module": "mixer", "retain": "values"},
        "missing": {"module": "unvisited-path"},
    }}
    augmented = station.handle({**req, "forward_observe": attachment})
    assert old[:-1] == augmented[:-1]
    assert old[0]["observe"]["value"] == 8.0
    done = augmented[-1]["done"]
    report = done["output"]["value"]
    assert done["n_forward"] == report["model_forward_calls"] == 1 and model.calls == 2
    assert report["consumers"]["downstream"]["values"] == [[[0.0], [0.0]]]
    assert report["consumers"]["root"]["values"] == [[[2 ** -40], [2 ** -40]]]
    assert report["consumers"]["missing"]["status"] == "missing" and done["n_errors"] == 0
    assert not model.mixer._forward_hooks


def test_measure_attachment_observes_the_selected_existing_row():
    model = LegacyModel().train()
    station = worker(model)
    plan = [{"quantity": "activation", "pathway_id": "mixer", "computes": "rms_norm"}]
    req = {"op": "measure", "model": "test", "input_ids": [[5, 11], [13, 17]], "plan": plan}
    old = station.handle(req)
    attachment = {"row": 1, "max_retained_bytes": 16, "consumers": {"root": {"path": ["logits"], "retain": "values"}}}
    augmented = station.handle({**req, "forward_observe": attachment})
    old_values = [row["bundle"]["value"] for row in old if "bundle" in row]
    new_values = [row["bundle"]["value"] for row in augmented if "bundle" in row]
    assert old_values and old_values == new_values
    assert old[-1]["done"]["n_forward"] == augmented[-1]["done"]["n_forward"] == 2 and model.calls == 4
    result = augmented[-1]["done"]["output"]["value"]
    assert result["model_forward_calls"] == 1 and result["row"]["index"] == 1
    assert result["training"] is False and model.training is True
    assert result["consumers"]["root"]["values"] == [[[13 + 2 ** -40], [17 + 2 ** -40]]]
    assert not model.mixer._forward_hooks


def test_probe_attachment_reads_its_chosen_call_without_repeating_readout():
    from atlas_runtime.probes.base import ProbeRegistry
    from atlas_runtime.probes.readout import ReadoutProbe

    class TwoCalls(ReadoutProbe):
        def collect(self, ctx):
            ctx.model(input_ids=ctx.batch.input_ids + 100)
            return super().collect(ctx)

    model = LegacyModel().eval()
    station = worker(model)
    registry = ProbeRegistry()
    registry.register(TwoCalls())
    station.registry_for = lambda _: registry
    station.row_source = lambda _: SimpleNamespace(rows_path="", tokenizer_path="", template_path="")
    station.select_rows = lambda *_: [{"id": "r", "ids": [5, 11], "seg": [0, 0], "body_start": 0}]
    station.seg_names = lambda _: []
    station.script_line = lambda _: "test"
    request = {"op": "probe", "probe": "readout", "model": "test"}
    older = station.handle(request)
    extra = {"forward_visit": 2, "max_retained_bytes": 16,
             "consumers": {"tap": {"path": ["logits"], "retain": "values"}}}
    augmented = station.handle({**request, "forward_observe": extra})
    old_values = [row["bundle"]["value"] for row in older if "bundle" in row]
    new_values = [row["bundle"]["value"] for row in augmented if "bundle" in row]
    assert old_values and old_values == new_values
    assert model.calls == 4
    result = augmented[-1]["done"]["output"]["value"]
    assert result["model_forward_calls"] == 1 and result["probe_row_model_forward_calls"] == 2
    assert result["consumers"]["tap"]["values"] == [[[5 + 2 ** -40], [11 + 2 ** -40]]]
    unavailable = station.handle({**request, "forward_observe": {**extra, "forward_visit": 3}})
    assert [row["bundle"]["value"] for row in unavailable if "bundle" in row] == old_values
    missing = unavailable[-1]["done"]["output"]["value"]
    assert missing["status"] == "missing" and missing["model_forward_calls"] == 0 and model.calls == 6
    assert not model._forward_hooks and not model._forward_pre_hooks
