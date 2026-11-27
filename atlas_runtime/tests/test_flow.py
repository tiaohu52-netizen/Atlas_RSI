#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tests/test_flow.py —— atlas.plan/1 执行器（flow.py）的合同测试。

覆盖：
  * 计划加载 / JSON Schema 往返校验；
  * Rust validator 拒绝路径（预算超额 ⇒ CLI 退出码 2，绝不执行）；
  * ngram_stats 在合成 token 列表上的精确统计；
  * 两条决策规则；
  * run_receipt 字段（含 validator / evidence / budget / wall_seconds）；
  * 非 ready 节点跳过并记录。
"""
from __future__ import annotations

import copy
import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
RUNTIME = os.path.dirname(HERE)
ROOT = os.path.dirname(RUNTIME)
for _p in (RUNTIME, ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from atlas_runtime import flow                                          # noqa: E402
from atlas_runtime.commands import run_flow as RF                       # noqa: E402
from atlas_runtime.contract.generated import artifact_id

PLANS = os.path.join(ROOT, "plans")
HEAD_PLAN = os.path.join(PLANS, "head_causal.plan.json")
NGRAM_PLAN = os.path.join(PLANS, "ngram_coverage.plan.json")
SCHEMA = os.path.join(ROOT, "schemas", "atlas.plan.schema.json")


# ------------------------------------------------------------------ 计划
@pytest.mark.parametrize("path", [HEAD_PLAN, NGRAM_PLAN])
def test_plan_load_and_schema_roundtrip(path):
    plan = flow.load_plan(path)
    flow.validate_plan_schema(plan, SCHEMA)
    # JSON 往返后仍然合法（生产者/工具链共用同一契约）
    again = json.loads(json.dumps(plan, ensure_ascii=False))
    flow.validate_plan_schema(again, SCHEMA)
    assert plan["schema"] == artifact_id("plan", 1)
    assert len(flow.plan_sha256(path)) == 64
    ids = [n["id"] for n in plan["nodes"]]
    assert ids[0] == "batches"
    assert plan["meta"]["seed"] == 20261021
    assert plan["meta"]["model"]["weight_hash"] == "25b84fcef5aa9835"
    assert plan["meta"]["corpus"]["fingerprint"] == "36c1a1f2098523a9"


def test_schema_rejects_unknown_field():
    plan = flow.load_plan(HEAD_PLAN)
    bad = copy.deepcopy(plan)
    bad["meta"]["unexpected"] = 1
    with pytest.raises(Exception):
        flow.validate_plan_schema(bad, SCHEMA)


def test_rust_rejection_path_exits_2(tmp_path):
    """预算超额计划必须被 Rust validator 拒绝（退出码 2），且不产生 receipt。"""
    plan = flow.load_plan(HEAD_PLAN)
    plan["meta"]["budget"]["max_forward"] = 4      # 计划声明 16 次前向
    plan_path = tmp_path / "budget_exceeded.plan.json"
    plan_path.write_text(json.dumps(plan, ensure_ascii=False), encoding="utf-8")
    out = tmp_path / "out"
    # PY-8：run_flow 不再有 argv 入口，改吃 typed 入参；断言的仍是**同一条**义务——
    # Rust validator 的拒绝状态必须原样透出为退出码 2（不是被 Python 折成 1）。
    rc = RF.main(RF.RunFlowArgs(plan=str(plan_path), out=str(out), device="cpu"))
    assert rc == 2
    assert not (out / "run_receipt.json").exists()


# ------------------------------------------------------------------ ngram_stats
def _dataset(train, holdout):
    return flow.DatasetContext(
        chapters=train, holdout_chapters=holdout,
        batches=[], tokenizer=None, device="cpu", seed=20261021,
        corpus_path="synthetic", corpus_fingerprint="0" * 16,
        model_spec="hf:/nonexistent")


def test_ngram_stats_synthetic():
    ds = _dataset([[1, 2, 3], [1, 4]], [[1, 2, 5]])
    cov = flow.compute_ngram_stats({"n": 2}, ds)
    assert cov["n"] == 2
    assert cov["train_tokens"] == 5
    assert cov["holdout_tokens"] == 3
    assert cov["unique_train"] == 4
    assert cov["unique_holdout"] == 3
    assert cov["unseen_rate"] == pytest.approx(1.0 / 3.0)      # {5} 未见
    assert cov["hapax_rate"] == pytest.approx(3.0 / 4.0)        # 2/3/4 各 1 次
    # holdout bigrams: (1,2) 见 train、(2,5) 未见 ⇒ 1/2 次出现是 repeat
    assert cov["bigram_repeat_share"] == pytest.approx(0.5)


def test_ngram_stats_refuses_missing_holdout():
    with pytest.raises(flow.FlowError):
        flow.compute_ngram_stats({"n": 2}, _dataset([[1, 2, 3]], []))


# ------------------------------------------------------------------ compare / decide
def test_compare_paired_t_and_bootstrap():
    base = flow.MetricSeries(values=[1.0, 2.0, 3.0, 4.0], mean=2.5, n=4)
    after = flow.MetricSeries(values=[1.5, 2.5, 2.5, 4.5], mean=2.75, n=4)
    out = flow.compare_series(
        {"method": "paired_t", "bootstrap": 2000, "alpha": 0.05},
        base, after, seed=20261021)
    assert out["delta"] == pytest.approx(0.25)
    assert out["n_pairs"] == 4
    assert out["method"].startswith("paired_t")
    assert out["alpha"] == pytest.approx(0.05)
    assert out["ci_low"] <= out["delta"] <= out["ci_high"]
    assert 0.0 <= out["p"] <= 1.0
    # 固定 seed ⇒ 同一输入两次 bootstrap 结果一致
    out2 = flow.compare_series(
        {"method": "paired_t", "bootstrap": 2000, "alpha": 0.05},
        base, after, seed=20261021)
    assert out2["ci_low"] == out["ci_low"]
    assert out2["ci_high"] == out["ci_high"]


def test_decide_p_rule():
    params = {"rule": "p_lt_alpha_and_abs_delta_ge", "min_abs_delta": 0.01}
    ok = flow.decide(params, {"p": 0.01, "alpha": 0.05, "delta": 0.02,
                              "n_pairs": 8})
    assert ok["accept"] is True
    bad_p = flow.decide(params, {"p": 0.2, "alpha": 0.05, "delta": 0.02})
    assert bad_p["accept"] is False
    bad_delta = flow.decide(params, {"p": 0.01, "alpha": 0.05,
                                     "delta": -0.001})
    assert bad_delta["accept"] is False       # 用 |delta| 判阈值
    assert "reason" in bad_delta and "inputs" in bad_delta


def test_decide_coverage_rule():
    params = {"rule": "coverage_unseen_ge", "min_abs_delta": 0.4}
    assert flow.decide(params, {"unseen_rate": 0.5318})["accept"] is True
    assert flow.decide(params, {"unseen_rate": 0.3})["accept"] is False


# ------------------------------------------------------------------ receipt
def _synthetic_validator_receipt():
    return {"schema": "atlas.plan.receipt/1", "status": "valid",
            "n_nodes": 3, "n_ready": 3}


@pytest.mark.skipif(not flow.DEFAULT_CORPUS or not os.path.isfile(flow.DEFAULT_CORPUS),
                    reason="需要真实语料（ATLAS_CORPUS 指向 corpus_*_chapters.json）才能加载 tokenizer/章")
def test_run_receipt_fields_and_skip_recording(tmp_path):
    plan = flow.load_plan(NGRAM_PLAN)
    ex = flow.Executor(plan, plan_path=NGRAM_PLAN, device="cpu",
                       argv=["pytest", "run_flow", "--plan", NGRAM_PLAN])
    receipt = ex.execute(_synthetic_validator_receipt())
    flow.write_json_atomic(str(tmp_path / "run_receipt.json"), receipt)
    on_disk = json.loads((tmp_path / "run_receipt.json").read_text("utf-8"))

    assert on_disk["schema"] == artifact_id("plan.run", 1)
    assert on_disk["plan_sha256"] == flow.plan_sha256(NGRAM_PLAN)
    assert on_disk["validator"]["status"] == "valid"
    assert on_disk["status"] == "ok"
    assert on_disk["wall_seconds"] >= 0
    assert on_disk["device"] == "cpu"
    assert on_disk["budget"]["max_forward"] == 0
    assert on_disk["budget"]["actual_forward"] == 0
    ev = on_disk["evidence"]
    assert ev["seed"] == 20261021
    assert ev["device"] == "cpu"
    assert ev["argv"]
    assert ev["corpus"]["fingerprint_observed"] == "36c1a1f2098523a9"
    assert ev["corpus"]["match"] is True
    # ngram 计划不加载模型 ⇒ observed 必须为空，不伪造
    assert ev["model"]["weight_hash_observed"] is None
    stats = on_disk["nodes"]["stats"]
    assert stats["status"] == "ok"
    cov = stats["outputs"]["coverage"]
    assert set(cov) == {"n", "train_tokens", "holdout_tokens", "unseen_rate",
                        "hapax_rate", "bigram_repeat_share", "unique_train",
                        "unique_holdout"}
    assert cov["n"] == 2
    assert cov["unseen_rate"] == pytest.approx(0.5318559556786704)
    decision = on_disk["nodes"]["gate"]["outputs"]["decision"]
    assert decision["accept"] is True            # 0.5319 >= 0.4
    assert "next_action" not in on_disk

    # 非 ready 节点 ⇒ 跳过；下游因缺输入也跳过；都进 skipped 清单
    plan2 = copy.deepcopy(plan)
    for node in plan2["nodes"]:
        if node["id"] == "stats":
            node["status"] = "missing"
            node["reason"] = "test: 故意标记 missing"
    ex2 = flow.Executor(plan2, plan_path=NGRAM_PLAN, device="cpu")
    rec2 = ex2.execute(_synthetic_validator_receipt())
    assert rec2["status"] == "ok"
    assert rec2["nodes"]["stats"]["status"] == "skipped"
    assert rec2["nodes"]["gate"]["status"] == "skipped"
    skipped_ids = {s["node"] for s in rec2["skipped"]}
    assert {"stats", "gate"} <= skipped_ids
    assert "test: 故意标记 missing" in \
        rec2["nodes"]["stats"]["diagnostics"]["reason"]

    # 决策拒绝 ⇒ receipt 附 next_action（执行本身仍是 ok）
    plan3 = copy.deepcopy(plan)
    for node in plan3["nodes"]:
        if node["id"] == "gate":
            node["params"]["min_abs_delta"] = 0.9
    rec3 = flow.Executor(plan3, plan_path=NGRAM_PLAN,
                         device="cpu").execute(_synthetic_validator_receipt())
    assert rec3["status"] == "ok"
    assert rec3["nodes"]["gate"]["outputs"]["decision"]["accept"] is False
    assert rec3["next_action"]["node"] == "gate"
    assert rec3["next_action"]["action"] == "reject_hypothesis"
