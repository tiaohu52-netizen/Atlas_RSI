"""Synthetic worker generation: real forward, token callbacks, and honest statuses."""
from __future__ import annotations

import importlib.util
import types
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "atlas_worker_synthetic_generation", ROOT / "python" / "atlas_worker.py")
assert SPEC is not None and SPEC.loader is not None
worker = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(worker)


@pytest.fixture()
def runner():
    args = types.SimpleNamespace(device="cpu", snapshot_id="synthetic-test", rowset="",
                                 cut=0, n=1, rows="", template="", tokenizer="",
                                 seg_names="", guard_pct=92.0)
    return worker.Worker(args)


def test_synthetic_generation_emits_tokens_and_observed_node_values(runner, tmp_path):
    loaded = runner.load("synth:dense")
    plan = tmp_path / "generation.json"
    plan.write_text(
        '{"nodes":[{"id":"layer0","target":"model.layers.0",'
        '"capture":"stats_only","port":"output"}]}',
        encoding="utf-8")
    out = runner.handle({"op": "generate", "model": "synth:dense",
                         "input_ids": [1, 2, 3], "max_new_tokens": 3,
                         "plan": str(plan)})
    observes = [row["observe"] for row in out if "observe" in row]
    tokens = [row["observe"] for row in out
              if row.get("observe", {}).get("event") == "token"]
    node = [row for row in observes if row.get("node") == "layer0"]
    assert len(tokens) == 3
    assert [row["index"] for row in tokens] == [1, 2, 3]
    assert node and all(row["status"] == "ok" and "value" in row for row in node)
    generated = [row["observe"] for row in out
                 if row.get("observe", {}).get("node") == "generation.sequence"][0]
    assert len(generated["value"]) == 6
    assert generated["unit"] == "token"
    assert out[-1]["done"]["n_errors"] == 0
    assert loaded.model.training is False


def test_synthetic_generation_missing_node_is_not_observed(runner, tmp_path):
    plan = tmp_path / "missing.json"
    plan.write_text(
        '{"nodes":[{"id":"missing","target":"model.layers.99",'
        '"capture":"stats_only","port":"output"}]}',
        encoding="utf-8")
    with pytest.raises(ValueError, match="resolved to no modules"):
        runner.handle({"op": "generate", "model": "synth:dense",
                       "input_ids": [1, 2], "max_new_tokens": 1,
                       "plan": str(plan)})


def test_synthetic_generation_rejects_non_positive_budget(runner):
    with pytest.raises(ValueError, match="max_new_tokens"):
        runner.handle({"op": "generate", "model": "synth:dense",
                       "input_ids": [1, 2], "max_new_tokens": 0})
