"""Tests for G1.1 Perceptron/XOR obstruction and G2.1 VC/PAC uniform convergence."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas_runtime.specimens.papers.early_ml import (
    pac_sample_complexity,
    perceptron,
    run_g1_1_triplet,
    run_g2_1_triplet,
    sauer_shelah_bound,
    vc_pac,
)


def test_g1_1_perceptron_and_xor_algebraic_obstruction_triplet() -> None:
    report = run_g1_1_triplet()
    scores = report["scores"]
    assert scores["qualified"] is True
    assert scores["scores"]["recovery"]["qualified"] is True
    assert scores["scores"]["rejection"]["accepted_when_expected_reject"] == []
    assert scores["scores"]["false_positive"]["count"] == 0
    assert scores["scores"]["cross_task_reuse"]["qualified"] is True
    neg = report["cases"]["neg"]
    assert neg["status"] == "rejected"
    assert neg["algebraic_obstruction"]["order_one_representable"] is False
    assert set(neg["algebraic_obstruction"]["pure_interaction_participants"]) == {"x0", "x1"}


def test_perceptron_reuses_arbitrary_caller_separable_and_nonlinear_data() -> None:
    and_gate = perceptron({"X": [[0, 0], [0, 1], [1, 0], [1, 1]], "y": [0, 0, 0, 1], "degree": 1})
    assert and_gate["status"] == "ready"
    assert and_gate["novikoff_satisfied"] is True

    # Caller lifts parity-3? Degree 2 handles 2-bit XNOR on different label polarity
    xnor = perceptron({"X": [[0, 0], [0, 1], [1, 0], [1, 1]], "y": [1, 0, 0, 1], "degree": 2})
    assert xnor["status"] == "ready"
    assert xnor["accuracy"] == 1.0


def test_g2_1_vc_pac_triplet_and_undersampled_zero_error_gate() -> None:
    report = run_g2_1_triplet()
    scores = report["scores"]
    assert scores["qualified"] is True
    assert report["cases"]["neg"]["empirical_error"] == 0.0
    assert report["cases"]["neg"]["status"] == "undetermined"
    assert report["cases"]["neg"]["reason"] == "insufficient_sample_complexity_for_pac_guarantee"
    assert scores["scores"]["false_positive"]["placebo_kind"] == "V3"
    assert scores["scores"]["false_positive"]["count"] == 0


def test_vc_pac_growth_and_unrealizable_rejection() -> None:
    assert sauer_shelah_bound(5, 2) == 16  # 1 + 5 + 10
    assert pac_sample_complexity(2, 0.1, 0.05) > 200
    unreal = vc_pac({"xs": [0.1, 0.3, 0.5, 0.7], "ys": [1, 0, 1, 0], "d_vc": 2, "epsilon": 0.2, "delta": 0.1})
    assert unreal["status"] == "rejected"
    assert unreal["reason"] == "unrealizable_concept_outside_hypothesis_class"
