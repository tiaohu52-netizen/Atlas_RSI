"""Tests for Wave-2 certifiability, Neural Collapse, and DP-SGD papers (G5.4, G5.5, G5.6)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas_runtime.specimens.papers.certifiability_collapse import (
    run_g5_4_triplet,
    run_g5_5_triplet,
    run_g5_6_triplet,
)


def test_g5_4_lipschitz_affine_f1_envelope_triplet() -> None:
    report = run_g5_4_triplet()
    assert report["scores"]["qualified"] is True
    assert report["cases"]["pos"]["empirical_max_l2_shift"] <= report["cases"]["pos"]["affine_l2_bound"] + 1e-9
    assert report["cases"]["neg"]["status"] == "rejected"
    assert report["cases"]["placebo"]["nullspace_shift"] == 0.0


def test_g5_5_neural_collapse_etf_and_minority_collapse_triplet() -> None:
    report = run_g5_5_triplet()
    assert report["scores"]["qualified"] is True
    assert report["cases"]["pos"]["nc4_ncc_agreement"] == 1.0
    assert report["cases"]["neg"]["status"] == "rejected"
    assert report["cases"]["neg"]["reason"] == "etf_symmetry_broken_minority_collapse"


def test_g5_6_dp_sgd_rdp_moments_and_clipping_triplet() -> None:
    report = run_g5_6_triplet()
    assert report["scores"]["qualified"] is True
    assert report["cases"]["pos"]["tighter_than_naive"] is True
    assert report["cases"]["neg"]["status"] == "rejected"
    assert report["cases"]["neg_zero_delta"]["status"] == "rejected"
    assert report["cases"]["placebo"]["canary_sum_shift"] == 0.0
