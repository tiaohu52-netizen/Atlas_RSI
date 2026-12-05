"""ROME 的邻域漂移特异性闸门不得在空 K_preserve 上空过。

`rome_edit` 曾经在 `K_preserve` 为空时把 `max_neighbor_drift` / `mean_neighbor_drift`
折成 0.0，于是紧跟其后的特异性闸门（`max_neighbor_drift > specificity_tol`）
以 0.0 空过——什么都没检查却报了通过。空集上的最大值在数学上未定义，不是 0。

现在：没有保留键就没有漂移读数（None）；闸门在 `enforce_specificity` 为真时具名拒绝
（undetermined + 具名原因），不许出现「什么都没查却报通过」。
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas_runtime.specimens.papers.llm_mechanisms import rome_edit

SOURCE = ROOT / "atlas_runtime" / "specimens" / "papers" / "llm_mechanisms.py"


def _request(**overrides):
    """一个最小的 ROME 请求；默认没有保留键（`K_preserve` 缺省 ⇒ 空集）。"""
    request = {
        "W": [[1.0, 0.0], [0.0, 1.0]],
        "k_star": [1.0, 0.0],
        "v_target": [2.0, 0.0],
        "covariance_mode": "naive_identity",
    }
    request.update(overrides)
    return request


def test_an_empty_preserved_key_set_cannot_pass_the_specificity_gate():
    report = rome_edit(_request())
    assert report["status"] == "undetermined", report
    assert report["reason"] == "specificity_undetermined_no_preserved_keys", report
    assert report["max_neighbor_drift"] is None, report
    assert report["mean_neighbor_drift"] is None, report


def test_disabling_the_gate_still_invents_no_drift_reading():
    report = rome_edit(_request(enforce_specificity=False))
    assert report["status"] == "ready", report
    assert report["max_neighbor_drift"] is None, report
    assert report["mean_neighbor_drift"] is None, report


def test_a_measured_drift_is_still_reported_and_can_reject():
    report = rome_edit(
        _request(K_preserve=[[1.0, 0.0]], specificity_tolerance=1e-9)
    )
    assert report["status"] == "rejected", report
    assert report["reason"] == "collateral_specificity_drift_exceeded", report
    assert report["max_neighbor_drift"] > 0.0, report


def test_the_drift_readings_are_never_folded_into_zero():
    source = SOURCE.read_text(encoding="utf-8")
    for name in ("max_neighbor_drift", "mean_neighbor_drift"):
        assert (
            re.search(rf"{name}\s*=\s*0(\.0)?\b", source) is None
        ), f"{name} 不得被折成 0：空集上的漂移未定义，不是 0"
