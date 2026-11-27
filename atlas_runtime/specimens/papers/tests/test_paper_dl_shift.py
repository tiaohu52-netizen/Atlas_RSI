"""Tests for DL shift & UQ papers: G3.1 Double Descent, G3.2a NTK, G3.2b Lottery Ticket, G3.3 EoS, G3.4 Split Conformal."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas_runtime.specimens.papers.dl_dynamics_uq import (
    edge_of_stability,
    run_g3_3_triplet,
    run_g3_4_triplet,
    split_conformal,
)
from atlas_runtime.specimens.papers.dl_theory import (
    analytic_isotropic_double_descent_risk,
    double_descent,
    lottery_ticket,
    ntk,
    run_g3_1_triplet,
    run_g3_2a_triplet,
    run_g3_2b_triplet,
)


def test_g3_1_double_descent_triplet_and_u_law_refutation() -> None:
    report = run_g3_1_triplet()
    scores = report["scores"]
    assert scores["qualified"] is True
    assert report["cases"]["neg"]["status"] == "refuted"
    assert analytic_isotropic_double_descent_risk(0.5, 1.0, 1.0) == 1.0
    assert analytic_isotropic_double_descent_risk(1.0, 1.0, 1.0) is None
    assert analytic_isotropic_double_descent_risk(3.0, 0.5, 1.0) is not None


def test_g3_2a_ntk_epistemic_regime_gating_and_triplet() -> None:
    report = run_g3_2a_triplet()
    scores = report["scores"]
    assert scores["qualified"] is True
    assert report["cases"]["pos"]["epistemic_verdict"]["status"] == "admitted"
    assert report["cases"]["neg"]["status"] == "rejected"
    assert report["cases"]["neg"]["epistemic_verdict"]["proposal"]["status"] == "proposal"


def test_g3_2b_lottery_ticket_rewind_triplet_and_zero_leak() -> None:
    report = run_g3_2b_triplet()
    scores = report["scores"]
    assert scores["qualified"] is True
    assert report["cases"]["placebo"]["pruned_leak_max"] == 0.0
    assert report["cases"]["neg"]["status"] == "rejected"


def test_g3_3_edge_of_stability_triplet_and_backends() -> None:
    report = run_g3_3_triplet()
    scores = report["scores"]
    assert scores["qualified"] is True
    assert report["cases"]["neg_missing_backend"]["status"] == "needs_backend"
    assert report["cases"]["neg"]["status"] == "rejected"


def test_g3_4_split_conformal_repeated_coverage_ties_shift_and_utility() -> None:
    report = run_g3_4_triplet()
    scores = report["scores"]
    assert scores["qualified"] is True
    assert report["cases"]["neg"]["status"] == "rejected"
    assert report["cases"]["placebo"]["utility_informative"] is False
    assert report["cases"]["placebo"]["mean_empirical_coverage"] >= 0.84

    # Ties weaken upper coverage guarantee -> upper_coverage_bound must be omitted (None)
    tied = split_conformal({
        "alpha": 0.1,
        "calibration_scores": [0.5] * 20,
        "test_scores": [0.5] * 10,
    })
    assert tied["ties_present"] is True
    assert tied["upper_coverage_bound"] is None
