"""worker 新探针注册与请求扩展的最小负例测试。"""
from __future__ import annotations

import importlib.util
import types
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("atlas_worker_test", ROOT / "python" / "atlas_worker.py")
assert SPEC is not None and SPEC.loader is not None
worker = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(worker)


def test_batch_identity_distinguishes_targets_and_scored_positions():
    batch = types.SimpleNamespace(input_ids=torch.tensor([[1, 2, 3]]),
                                  target_ids=torch.tensor([[-100, 2, 3]]),
                                  positions=torch.tensor([[False, True, True]]),
                                  seg_ids=None, seg_names=[])
    first = worker._batch_sample_identity(batch, 0)
    batch.positions = torch.tensor([[False, False, True]])
    second = worker._batch_sample_identity(batch, 0)
    assert first["token_sha256"] == second["token_sha256"]
    assert first["batch_sha256"] != second["batch_sha256"]
    batch.positions = torch.tensor([[False, True, True]])
    batch.target_ids = torch.tensor([[-100, 2, 4]])
    assert first["batch_sha256"] != worker._batch_sample_identity(batch, 0)["batch_sha256"]


def test_condition_probe_records_the_effective_condition_batch(monkeypatch):
    from atlas_runtime.contract import Bundle, Caliber, Provenance

    class Registry:
        probes = {"condition": types.SimpleNamespace(available=lambda manifest: True)}

        def run(self, ctx, only):
            return [Bundle(key="abl.nll@" + name, value=1.0, kind="scalar", unit="nll",
                           axes={}, caliber=Caliber(estimator="test", rowset="test", n=1,
                                                    aggregation="mean", scope="n/a"),
                           provenance=Provenance(), meta={"condition": name})
                    for name in ctx.cache["conditions"]]

    args = types.SimpleNamespace(device="cpu", snapshot_id="s", rowset="test", cut=0,
                                 guard_pct=90, seg_names="")
    runner = worker.Worker(args)
    runner.row_source = lambda _: types.SimpleNamespace(rows_path="test")
    runner.select_rows = lambda *_: [{"id": "r", "ids": [1, 2, 3], "seg": [0, 0, 0], "body_start": 0}]
    runner.load = lambda *a, **k: types.SimpleNamespace(model=object(), manifest={})
    runner.load_tokenizer = lambda _: None
    runner.load_template = lambda _: ""
    runner.script_line = lambda _: "test"
    monkeypatch.setattr(worker, "build_registry", lambda _: Registry())
    output = runner.handle({"op": "probe", "model": "test", "probe": "condition",
                            "conditions": {"a": {"input_ids": [4, 5]},
                                           "b": {"input_ids": [4, 5], "positions": [False, True]}}})
    bundles = {x["bundle"]["key"]: x["bundle"] for x in output if "bundle" in x}
    # 读数不再被跨样本聚合 ⇒ 每个条件的批次身份记在**执行收据**里（PY-9），
    # 而不是旧版按展平下标填的 samples_per_cell。
    a = bundles["abl.nll@a"]["caliber"]["extra"]["execution_receipt"]["samples_by_condition"]["a"]
    b = bundles["abl.nll@b"]["caliber"]["extra"]["execution_receipt"]["samples_by_condition"]["b"]
    assert a["token_sha256"] == b["token_sha256"]
    assert a["batch_sha256"] != b["batch_sha256"]
    assert a["token_sha256"] == worker.digest_json([4, 5])


def test_all_declared_probe_names_have_a_registry():
    assert "attnflow" in worker.PROBE_NAMES
    assert "condition" in worker.PROBE_NAMES
    for name in worker.PROBE_NAMES:
        registry = worker.build_registry(name)
        assert registry.probes, name


def test_attnflow_and_condition_registered_classes():
    assert "attnflow" in worker.build_registry("attnflow").probes
    assert "abl" in worker.build_registry("condition").probes


def test_probe_extra_is_explicit_and_validated():
    assert worker._probe_extra({"attn_frame": "all", "attnflow_topk": 4}) == {
        "attn_frame": "all",
        "attnflow_topk": 4,
    }
    with pytest.raises(ValueError):
        worker._probe_extra({"attn_frame": "body"})
    with pytest.raises(ValueError):
        worker._probe_extra({"attnflow_topk": 0})
    with pytest.raises(ValueError):
        worker._probe_extra({"attnflow_topk": True})


def test_condition_cache_builds_one_row_tensors():
    cache = worker._condition_cache(
        {
            "conditions": {
                "C_empty": {
                    "input_ids": [1, 2, 3],
                    "target_ids": [-100, 2, 3],
                    "seg_ids": [0, 0, 0],
                    "positions": [False, True, True],
                }
            }
        },
        "cpu",
    )
    item = cache["C_empty"]
    assert item["input_ids"].shape == (1, 3)
    assert item["target_ids"].tolist() == [[-100, 2, 3]]
    assert item["positions"].dtype == torch.bool
    assert item["positions"].tolist() == [[False, True, True]]

    defaults = worker._condition_cache(
        {"conditions": {"C": {"input_ids": [4, 5]}}}, "cpu"
    )["C"]
    assert defaults["target_ids"].tolist() == [[4, 5]]
    assert defaults["seg_ids"].tolist() == [[0, 0]]
    assert defaults["positions"].tolist() == [[True, True]]

    with pytest.raises(ValueError):
        worker._condition_cache({"conditions": {"C": {"input_ids": []}}}, "cpu")
    with pytest.raises(ValueError):
        worker._condition_cache({"conditions": {}}, "cpu")
