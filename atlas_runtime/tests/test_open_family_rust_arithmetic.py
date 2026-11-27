"""W3 对账：open_families 的 L2 读数由 Rust 公式求出，与独立解析参照逐位一致。

生产代码里已经没有 hit / nll / entropy 的算式（PY-1）；这里保留的 math 实现是
**测试侧的独立 oracle**，用途是证明 Rust 求值链没有改变读数口径（设计规范 §6.5
「同一读数的 L2 派生由 IR 文档经 atlas compute run 复算，与旧实现逐位一致」）。

这些夹具是 synthetic-only：不加载真实模型、不构成 real_evidence。
"""
from __future__ import annotations

import math

import pytest

from atlas_runtime import adapters


def _independent_oracle(logits, targets):
    """与迁移前 _readout_from_logits 相同的解析式，独立写在测试里作参照。"""
    hits, nll, entropy = 0, 0.0, 0.0
    for row, target in zip(logits, targets):
        peak = max(row)
        exps = [math.exp(x - peak) for x in row]
        total = sum(exps)
        probs = [x / total for x in exps]
        hits += int(max(range(len(row)), key=row.__getitem__) == target)
        nll -= math.log(probs[target])
        entropy -= sum(p * math.log(p) for p in probs if p)
    n = float(len(targets))
    return {"hit": hits / n, "nll": nll / n, "entropy": entropy / n}


@pytest.mark.parametrize("seed,ids,targets", [
    (0, [1, 2, 3, 4], [2, 3, 4, 5]),
    (7, [0, 5, 9, 16, 3], [1, 2, 3, 4, 5]),
    (11, [2], [2]),
])
def test_readout_matches_independent_oracle(seed, ids, targets):
    loaded = adapters.load("blackbox:deterministic", seed=seed)
    logits = loaded.forward(ids)["logits"]
    result = loaded.readout(ids, targets)
    expected = _independent_oracle(logits, targets)
    for key in ("hit", "nll", "entropy"):
        assert abs(float(result[key]) - expected[key]) <= 1e-9 * max(
            1.0, abs(expected[key])), (key, result[key], expected[key])


def test_readout_names_the_rust_formulas_in_provenance():
    loaded = adapters.load("blackbox:deterministic", seed=3)
    result = loaded.readout([1, 2], [2, 3])
    derivation = result["derivation"]
    assert derivation["level"] == "l2"
    assert derivation["evaluator"].startswith("atlas compute run")
    assert derivation["hit"] == "atlas.top1_hit"
    assert derivation["nll"] == "atlas.nll_mean"
    assert "atlas.softmax_entropy_rows" in derivation["entropy"]
    assert result["provenance"]["synthetic"] is True


def test_stateful_readout_still_replays_through_the_ir_channel():
    loaded = adapters.load("stateful:counter", seed=11)
    first = loaded.readout([1, 2], [2, 3])
    second = loaded.readout([1, 2], [2, 3])
    assert first["nll"] != second["nll"]
    loaded.model.reset()
    replay = loaded.readout([1, 2], [2, 3])
    assert replay["nll"] == first["nll"]
    assert replay["entropy"] == first["entropy"]
