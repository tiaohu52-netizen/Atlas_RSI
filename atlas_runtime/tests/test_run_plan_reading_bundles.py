"""run_plan 的读数接线：执行器交的 dict 读数原样出 bundle（不折成标量、不跨行平均）。

查的是执行器返回值 ⇒ 快照这一段接线与产物的值/轴/单位形状。
"""
from __future__ import annotations

import json

import numpy as np

from atlas_runtime import measure
from atlas_runtime.checks import check_artifact
from atlas_runtime.commands import run_plan as cmd


DECLARATION = {
    "schema": "atlas.declaration/3",
    "model": "test",
    "observables": [{"quantity": "q", "computes": "rms_norm", "unit": "scalar",
                     "estimator": "atlas_runtime.measure.rms_norm", "scope": "n/a"}],
    "pathways": [{"id": "tap", "role": "norm-like"}],
}

PLAN = {"schema": "atlas.observation_plan/1", "model": "test",
        "n_items": 1, "n_ready": 1, "n_missing": 0,
        "items": [{"quantity": "q", "path": "tap", "pathway_id": "tap",
                   "computes": "rms_norm", "status": "ready"}]}


def test_reading_dict_becomes_array_bundle_per_row(tmp_path, monkeypatch):
    """执行器交 {"readings": {名: 数组}} ⇒ 每行一条 bundle，值仍是同一个数组。"""
    def fake_load(spec, device=None):
        return object(), None, {"spec": spec, "path": spec, "adapter": "test",
                                "location": spec, "row_source": None}

    def fake_declare(model, name=None):
        return {"roles": {"norm-like": ["tap"]}, "weight_hash": "sha256:test"}

    def fake_run_plan(model, ids, items, eval_pos=None, **kwargs):
        row = int(ids[0, 0])
        arr = np.full((2, 3), float(row), dtype=np.float32)
        return ({"q": {"tap": {"readings": {"activations": arr}, "level": "l1",
                       "ir_formula": "", "ir_inputs": "", "needs_formula": ""}}}, [])

    monkeypatch.setattr(cmd, "load_model", fake_load)
    monkeypatch.setattr(cmd, "declare", fake_declare)
    monkeypatch.setattr(cmd, "make_plan", lambda path: PLAN)
    monkeypatch.setattr(measure, "run_plan", fake_run_plan)

    out = tmp_path / "out"
    rc = cmd.main(cmd.RunPlanArgs(model="test", out=str(out), n=2, cut=2,
                                  device="cpu", input_ids=[[1, 0], [2, 0]]))
    assert rc == 0

    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["n_bundles"] == 2
    keys = sorted(manifest["bundles"])
    assert keys == ["measure.q.activations@tap@r0", "measure.q.activations@tap@r1"]

    for key, digest in sorted(manifest["bundles"].items()):
        sidecar = json.loads((out / "objects" / digest[:2] / digest).read_text(encoding="utf-8"))
        assert sidecar["kind"] == "matrix"
        assert sidecar["value"]["shape"] == [2, 3]
        assert sidecar["axis_of_dim"] == ["position", "feature"]
        assert sidecar["axes"]["position"]["labels"] == [0, 1]
        assert sidecar["axes"]["feature"]["labels"] == [0, 1, 2]
        assert sidecar["caliber"]["aggregation"] == "none"
        assert sidecar["caliber"]["extra"]["level"] == "l1"
        assert sidecar["meta"]["reading"] == "activations"

    assert json.loads((out / "missing.json").read_text(encoding="utf-8")) == []
    assert check_artifact(str(out)) == []


def test_target_reading_keeps_index_unit(tmp_path, monkeypatch):
    """next-token 读数的 target 是词表下标，单位不能写成 scalar。"""
    def fake_load(spec, device=None):
        return object(), None, {"spec": spec, "path": spec, "adapter": "test",
                                "location": spec, "row_source": None}

    def fake_declare(model, name=None):
        return {"roles": {"norm-like": ["tap"]}, "weight_hash": "sha256:test"}

    def fake_run_plan(model, ids, items, eval_pos=None, **kwargs):
        logits = np.zeros((2, 4), dtype=np.float32)
        target = np.asarray([0, 1], dtype=np.int64)
        return ({"q": {"tap": {"readings": {"logits": logits, "target": target},
                       "level": "l1", "ir_formula": "nll_mean", "ir_inputs": "",
                       "needs_formula": ""}}}, [])

    monkeypatch.setattr(cmd, "load_model", fake_load)
    monkeypatch.setattr(cmd, "declare", fake_declare)
    monkeypatch.setattr(cmd, "make_plan", lambda path: PLAN)
    monkeypatch.setattr(measure, "run_plan", fake_run_plan)

    out = tmp_path / "out"
    rc = cmd.main(cmd.RunPlanArgs(model="test", out=str(out), n=1, cut=2,
                                  device="cpu", input_ids=[[1, 0]]))
    assert rc == 0

    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    units = {}
    for key, digest in sorted(manifest["bundles"].items()):
        sidecar = json.loads((out / "objects" / digest[:2] / digest).read_text(encoding="utf-8"))
        units[sidecar["meta"]["reading"]] = sidecar["unit"]
    assert units == {"logits": "scalar", "target": "index"}


def test_reading_without_declared_unit_is_named_missing(tmp_path, monkeypatch):
    """形状不合的读数记具名缺失，不静默丢、也不折成通过。"""
    def fake_load(spec, device=None):
        return object(), None, {"spec": spec, "path": spec, "adapter": "test",
                                "location": spec, "row_source": None}

    def fake_declare(model, name=None):
        return {"roles": {"norm-like": ["tap"]}, "weight_hash": "sha256:test"}

    def fake_run_plan(model, ids, items, eval_pos=None, **kwargs):
        return ({"q": {"tap": {"readings": {"mystery": np.zeros((2,), dtype=np.float32)},
                       "level": "l1", "ir_formula": "", "ir_inputs": "",
                       "needs_formula": ""}}}, [])

    monkeypatch.setattr(cmd, "load_model", fake_load)
    monkeypatch.setattr(cmd, "declare", fake_declare)
    monkeypatch.setattr(cmd, "make_plan", lambda path: PLAN)
    monkeypatch.setattr(measure, "run_plan", fake_run_plan)

    out = tmp_path / "out"
    rc = cmd.main(cmd.RunPlanArgs(model="test", out=str(out), n=1, cut=2,
                                  device="cpu", input_ids=[[1, 0]]))
    assert rc == 0

    missing = json.loads((out / "missing.json").read_text(encoding="utf-8"))
    assert [m["reason"] for m in missing] == ["读数 mystery 没有声明的单位标签"]
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["n_bundles"] == 0
