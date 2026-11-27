"""worker ``op=param_edit`` regression — exact weight edits, reversible, honest.

Real torch forward (not a stub) because the obligations that matter are: the
edit really changes the loss, restoration is exact (digest-verified), coalitions
apply together, and a missing parameter is an error rather than a back-filled
baseline. Precision metrics come from the IR (slice_norm / ratio); the NLL
oracle here is test-side only (tests/ is outside the source gate).
"""
from __future__ import annotations

import base64
import importlib.util
import types
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "atlas_worker_param_edit_test", ROOT / "python" / "atlas_worker.py")
assert SPEC is not None and SPEC.loader is not None
worker = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(worker)

from atlas_runtime import adapters as AD                       # noqa: E402
from atlas_runtime.parameter_edit import (ParameterEdit,        # noqa: E402
                                          ParameterEditSpec, apply_parameter_edit)

VOCAB = 11
IDS = [3, 5, 2, 7, 1, 9, 4, 6]
LABELS = [-100, 5, 2, 7, 1, 9, 4, 6]


class ToyCausalLM(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(VOCAB, 8)
        self.layers = nn.ModuleList([nn.Linear(8, 8) for _ in range(3)])
        self.head = nn.Linear(8, VOCAB)

    def forward(self, input_ids=None, labels=None, **kw):
        x = self.embed(input_ids)
        for layer in self.layers:
            x = layer(x)
        logits = self.head(x)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits[:, :-1].reshape(-1, VOCAB),
                                   labels[:, 1:].reshape(-1), ignore_index=-100)
        return types.SimpleNamespace(logits=logits, loss=loss)


def make_runner(model, monkeypatch):
    args = types.SimpleNamespace(device="cpu", snapshot_id="pe-snap", rowset="", cut=0,
                                 n=1, rows="", template="", tokenizer="", seg_names="",
                                 guard_pct=92.0)
    runner = worker.Worker(args)

    class FakeAdapter:
        def load_kwargs(self, device):
            return {}

        def load(self, spec, device=None, **kw):
            return types.SimpleNamespace(model=model, manifest={"weight_hash": "toy-hash"},
                                         detach=lambda: None, close=lambda: None)

    monkeypatch.setattr(AD, "resolve", lambda spec: FakeAdapter())
    return runner


def case(cid="c0"):
    return {"id": cid, "input_ids": list(IDS), "labels": list(LABELS)}


def request(arms, **extra):
    req = {"op": "param_edit", "model": "toy", "cases": [case()], "arms": arms,
           "metric_inline_limit": 100000, "evidence_path": extra.pop("evidence_path")}
    req.update(extra)
    return req


def run(runner, req):
    return runner.handle(req)


def bundles_of(out):
    return {b["bundle"]["key"]: b["bundle"] for b in out if "bundle" in b}


def errors_of(out):
    return [e["error"] for e in out if "error" in e]


def decode(bundle):
    value = bundle["value"]
    dtype = {"f64": "<f8", "f32": "<f4", "i64": "<i8"}[value["dtype"]]
    return np.frombuffer(base64.b64decode(value["data_base64"]), dtype=dtype)


def test_op_discovered():
    from worker_protocol import worker_ops
    assert "param_edit" in worker_ops()


def test_zero_edit_changes_loss_and_restores(tmp_path, monkeypatch):
    torch.manual_seed(0)
    model = ToyCausalLM()
    before = model.layers[0].weight.detach().clone()
    runner = make_runner(model, monkeypatch)
    arms = [{"id": "baseline", "edits": []},
            {"id": "zero0", "edits": [{"parameter": "layers.0.weight", "op": "zero"}]}]
    out = run(runner, request(arms, evidence_path=str(tmp_path / "e.ndjson")))
    bs = bundles_of(out)
    assert "param_edit.loss.baseline" in bs and "param_edit.loss.zero0" in bs
    base = decode(bs["param_edit.loss.baseline"])
    edited = decode(bs["param_edit.loss.zero0"])
    assert not np.allclose(base, edited), "zero edit must change the loss"
    assert torch.equal(model.layers[0].weight.detach(), before), "must restore exactly"
    edits = bs["param_edit.loss.zero0"]["caliber"]["extra"]["edits"]
    assert edits[0]["op"] == "zero" and edits[0]["changed"] is True
    assert edits[0]["before_digest"] != edits[0]["after_digest"]
    assert edits[0]["delta_norm"] is not None and edits[0]["delta_norm"] > 0


def test_coalition_zero_two_params(tmp_path, monkeypatch):
    torch.manual_seed(0)
    model = ToyCausalLM()
    w0 = model.layers[0].weight.detach().clone()
    w1 = model.layers[1].weight.detach().clone()
    runner = make_runner(model, monkeypatch)
    arms = [{"id": "baseline", "edits": []},
            {"id": "coal", "edits": [{"parameter": "layers.0.weight", "op": "zero"},
                                     {"parameter": "layers.1.weight", "op": "zero"}]}]
    out = run(runner, request(arms, evidence_path=str(tmp_path / "e.ndjson")))
    bs = bundles_of(out)
    assert not np.allclose(decode(bs["param_edit.loss.baseline"]),
                           decode(bs["param_edit.loss.coal"]))
    assert torch.equal(model.layers[0].weight.detach(), w0)
    assert torch.equal(model.layers[1].weight.detach(), w1)
    assert len(bs["param_edit.loss.coal"]["caliber"]["extra"]["edits"]) == 2


def test_scale_and_set_ops(tmp_path, monkeypatch):
    torch.manual_seed(0)
    model = ToyCausalLM()
    w = model.layers[0].weight.detach().clone()
    runner = make_runner(model, monkeypatch)
    arms = [{"id": "half", "edits": [{"parameter": "layers.0.weight", "op": "scale", "value": 0.5}]},
            {"id": "set0", "edits": [{"parameter": "layers.0.weight", "op": "set", "value": 0.0}]}]
    out = run(runner, request(arms, evidence_path=str(tmp_path / "e.ndjson")))
    bs = bundles_of(out)
    # scale 0.5 then restored; set 0.0 equals zero edit loss
    assert "param_edit.loss.half" in bs and "param_edit.loss.set0" in bs
    assert torch.equal(model.layers[0].weight.detach(), w)


def test_missing_parameter_is_error(tmp_path, monkeypatch):
    torch.manual_seed(0)
    model = ToyCausalLM()
    runner = make_runner(model, monkeypatch)
    arms = [{"id": "baseline", "edits": []},
            {"id": "bad", "edits": [{"parameter": "layers.99.weight", "op": "zero"}]}]
    out = run(runner, request(arms, evidence_path=str(tmp_path / "e.ndjson")))
    bs = bundles_of(out)
    assert "param_edit.loss.bad" not in bs
    assert "param_edit.loss.baseline" in bs
    errs = errors_of(out)
    assert any(e["type"] == "Missing" for e in errs)
    done = [r["done"] for r in out if "done" in r][0]
    assert done["n_errors"] >= 1


def test_invalid_op_is_error(tmp_path, monkeypatch):
    torch.manual_seed(0)
    model = ToyCausalLM()
    runner = make_runner(model, monkeypatch)
    arms = [{"id": "bad", "edits": [{"parameter": "layers.0.weight", "op": "invert"}]}]
    out = run(runner, request(arms, evidence_path=str(tmp_path / "e.ndjson")))
    assert any(e["type"] == "InvalidEdit" for e in errors_of(out))


def test_metric_inline_limit_required(tmp_path, monkeypatch):
    torch.manual_seed(0)
    model = ToyCausalLM()
    runner = make_runner(model, monkeypatch)
    arms = [{"id": "baseline", "edits": []}]
    req = request(arms, evidence_path=str(tmp_path / "e.ndjson"))
    del req["metric_inline_limit"]
    with pytest.raises(ValueError):
        run(runner, req)


def test_oracle_equivalence_manual_zero(tmp_path, monkeypatch):
    """op zero edit == manually zeroing the weight and forwarding (exact)."""
    torch.manual_seed(0)
    model = ToyCausalLM()
    runner = make_runner(model, monkeypatch)
    arms = [{"id": "zero0", "edits": [{"parameter": "layers.0.weight", "op": "zero"}]}]
    out = run(runner, request(arms, evidence_path=str(tmp_path / "e.ndjson")))
    op_loss = float(decode(bundles_of(out)["param_edit.loss.zero0"])[0])
    saved = model.layers[0].weight.detach().clone()
    with torch.no_grad():
        model.layers[0].weight.zero_()
        ids = torch.tensor([IDS])
        lab = torch.tensor([LABELS])
        manual = model(input_ids=ids, labels=lab).loss.item()
        model.layers[0].weight.copy_(saved)
    assert abs(op_loss - manual) < 1e-6


def test_context_manager_restores_on_error():
    torch.manual_seed(0)
    model = ToyCausalLM()
    params = dict(model.named_parameters())
    w = model.layers[0].weight.detach().clone()
    pe = apply_parameter_edit(params, [ParameterEditSpec("layers.0.weight", "zero")], 100000)
    with pytest.raises(RuntimeError):
        with pe:
            assert not torch.equal(model.layers[0].weight.detach(), w)
            raise RuntimeError("boom")
    assert torch.equal(model.layers[0].weight.detach(), w)


def test_expert_schedule_param_edit_helper():
    """The expert_schedule integration applies a weight edit around the schedule
    and restores it; absent the field it is a no-op (backward compatible)."""
    from worker_op_expert_schedule import _maybe_param_edit
    torch.manual_seed(0)
    model = ToyCausalLM()
    experts = {"B": model}
    w = model.layers[0].weight.detach().clone()
    arm = {"param_edit": {"expert": "B", "metric_inline_limit": 100000,
                          "edits": [{"parameter": "layers.0.weight", "op": "zero"}]}}
    with _maybe_param_edit(arm, experts) as readings:
        assert torch.equal(model.layers[0].weight.detach(), torch.zeros_like(w))
        assert readings[0]["op"] == "zero" and readings[0]["changed"] is True
    assert torch.equal(model.layers[0].weight.detach(), w)
    with _maybe_param_edit({"id": "plain"}, experts) as readings:
        assert readings == []
        assert torch.equal(model.layers[0].weight.detach(), w)