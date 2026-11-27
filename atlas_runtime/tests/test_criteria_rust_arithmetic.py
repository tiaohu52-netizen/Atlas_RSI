"""W3 对账：判据层的 L2 算术由 Rust 公式求出，与独立解析参照逐位一致。

覆盖三条设计纪律：
  * 算术只有一份，在 ``crates/atlas-formula/formulas/model_math.atlas``；
    Python 只接 L1 读数与声明口径，产物 ``derivation`` 指回公式与 computation id；
  * 缩放因子（百分点）来自 ``atlas_runtime/data/caliber.json``，不是 Python 字面量；
  * coverage <= 0 ⇒ 分母这个事实缺失 ⇒ 不出 ``hit_per_pp`` 读数并点名原因，
    不用 NaN / 0 冒充结果（禁止项 5）。

测试里的 oracle 只是独立解析式，不参与生产求值。
"""
from __future__ import annotations

import pytest

from atlas_runtime.contract.core import Axis, Bundle, Caliber, Snapshot
from atlas_runtime.criteria import builtins
from atlas_runtime.criteria.core import EvalCtx

HIT_A = [0.4, 0.5, 0.6]
HIT_C = [0.2, 0.3, 0.4]


def _bundle(key, value, unit, **kw):
    return Bundle(key=key, value=value, unit=unit,
                  caliber=Caliber(estimator="test.fixture", rowset="fixture", n=1,
                                  aggregation="none", scope="n/a"), **kw)


def _ctx(tmp_path, coverage):
    seg = _bundle("abl.attn_seg@A_orig", [coverage, 0.5, 0.1, 0.15], "share",
                  kind="vector",
                  axes={"segment": Axis("segment", ["system", "body", "user_head", "other"])})
    return EvalCtx(Snapshot(root=str(tmp_path), snapshot_id="criteria-oracle"), extra={
        "abl.attn_seg@A_orig": seg,
        "abl.hit@A_orig": _bundle("abl.hit@A_orig", list(HIT_A), "share"),
        "abl.hit@C_empty": _bundle("abl.hit@C_empty", list(HIT_C), "share"),
        "readout.hit": _bundle("readout.hit", list(HIT_A), "share"),
        "readout.nll": _bundle("readout.nll", [0.5, 0.7, 0.9], "scalar"),
        "abl.hit@ctx_human": _bundle("abl.hit@ctx_human", list(HIT_A), "share"),
        "abl.hit@ctx_own": _bundle("abl.hit@ctx_own", list(HIT_C), "share"),
    })


def _mean(values):
    return sum(values) / len(values)


def test_bloat_full_chain_matches_independent_oracle(tmp_path):
    ctx = _ctx(tmp_path, coverage=0.25)
    out = builtins._c_attn_bloat(ctx)
    val = out["value"]
    h_a, h_c = _mean(HIT_A), _mean(HIT_C)
    d_hit = h_a - h_c
    assert val["coverage"] == pytest.approx(0.25)
    assert val["d_hit"] == pytest.approx(d_hit)
    assert val["hit_per_pp"] == pytest.approx(d_hit / 0.25 * 100.0)
    assert val["d_hit_pp"] == pytest.approx(d_hit * 100.0)
    assert val["d_hit_pp_abs"] == pytest.approx(abs(d_hit) * 100.0)
    assert val["body_share"] == pytest.approx(0.5)
    assert out["derivation"]["computation"] == "ir.criteria.attn_bloat"
    assert "atlas.scaled_ratio" in out["derivation"]["formulas"]
    assert "atlas.estimator_mean" in out["derivation"]["formulas"]
    assert out["derivation"]["missing"] == []


def test_zero_coverage_is_a_named_missing_not_nan(tmp_path):
    out = builtins._c_attn_bloat(_ctx(tmp_path, coverage=0.0))
    val = out["value"]
    assert val["hit_per_pp"] is None
    assert "不可识别" in out["verdict"]
    assert out["derivation"]["missing"][0]["quantity"] == "hit_per_pp"
    # 不依赖分母的量仍然如实给出，不因一条不可识别就把整链清空
    assert val["d_hit_pp_abs"] == pytest.approx(abs(_mean(HIT_A) - _mean(HIT_C)) * 100.0)
    assert "atlas.scaled_ratio" not in out["derivation"]["formulas"]


def test_readout_and_state_loss_are_evaluated_by_rust(tmp_path):
    ctx = _ctx(tmp_path, coverage=0.25)
    assert builtins._c_readout_hit(ctx)["value"] == pytest.approx(_mean(HIT_A))
    assert builtins._c_readout_nll(ctx)["value"] == pytest.approx(_mean([0.5, 0.7, 0.9]))
    assert builtins._c_state_loss(ctx)["value"] == pytest.approx(_mean(HIT_A) - _mean(HIT_C))


def test_percentage_points_factor_is_declared_data():
    from atlas_runtime import data_tables
    assert float(data_tables.entries("caliber", "percentage_points_factor")) == 100.0
