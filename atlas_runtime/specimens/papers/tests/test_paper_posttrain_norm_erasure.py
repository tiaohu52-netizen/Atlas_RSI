"""Tests for Group G6 papers: SAE, RMSNorm/LayerNorm, Muon, DPO, and LEACE (G6.1–G6.5)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
for extra in (ROOT, ROOT / "python"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from atlas_runtime.specimens.papers.llm_posttrain_norm_erasure import (
    dpo_alignment,
    leace_erasure,
    muon_orthogonal,
    rmsnorm_invariance,
    run_g6_1_triplet,
    run_g6_2_triplet,
    run_g6_3_triplet,
    run_g6_4_triplet,
    run_g6_5_triplet,
    sae_recovery,
    welch_coherence_bound,
)


def test_g6_1_sae_recovery_and_welch_bound_triplet() -> None:
    report = run_g6_1_triplet()
    assert report["scores"]["qualified"] is True
    assert report["cases"]["pos"]["mean_max_atom_cosine"] >= 0.94
    assert report["cases"]["pos"]["support_f1"] >= 0.90
    assert report["cases"]["neg"]["status"] == "rejected"
    assert report["cases"]["placebo_shift"] == 0.0
    assert abs(welch_coherence_bound(10, 6) - ((10 - 6) / (6 * 9)) ** 0.5) < 1e-12


def test_g6_2_rmsnorm_and_layernorm_ray_invariance_triplet() -> None:
    report = run_g6_2_triplet()
    assert report["scores"]["qualified"] is True
    assert report["cases"]["pos"]["ray_invariance_error"] <= 1e-12
    assert report["cases"]["neg"]["status"] == "rejected"
    assert report["cases"]["neg_unnorm"]["status"] == "rejected"
    assert report["cases"]["placebo"]["radial_shift"] == 0.0
    assert report["cases"]["reuse"]["constant_shift"] <= 1e-12


def test_g6_3_muon_polar_orthogonalization_triplet() -> None:
    report = run_g6_3_triplet()
    assert report["scores"]["qualified"] is True
    assert report["cases"]["pos"]["status"] == "ready"
    assert report["cases"]["neg"]["status"] == "rejected"
    assert report["cases"]["placebo"]["null_col_update_norm"] == 0.0


def test_g6_4_dpo_bradley_terry_alignment_triplet() -> None:
    report = run_g6_4_triplet()
    assert report["scores"]["qualified"] is True
    assert report["cases"]["pos"]["preference_accuracy"] == 1.0
    assert report["cases"]["neg"]["status"] == "rejected"
    assert report["cases"]["neg_no_ref"]["status"] == "rejected"
    assert report["cases"]["placebo"]["mean_implicit_reward_margin"] == 0.0
    assert report["cases"]["placebo"]["kl_anchor_l2_shift"] == 0.0


def test_g6_5_leace_concept_erasure_triplet() -> None:
    report = run_g6_5_triplet()
    assert report["scores"]["qualified"] is True
    assert report["cases"]["pos"]["max_abs_post_erasure_cov"] <= 1e-10
    assert report["cases"]["pos"]["post_erasure_linear_probe_r2"] <= 1e-10
    assert report["cases"]["neg"]["status"] == "rejected"
    assert report["cases"]["pos"]["nuisance_coord_shift"] <= 1e-11


def test_g6_caller_supplied_validation_fail_closed() -> None:
    import pytest

    with pytest.raises(ValueError):
        sae_recovery({"X": []})
    with pytest.raises(ValueError):
        rmsnorm_invariance({"x": [1.0, 2.0], "norm_kind": "unknown"})
    with pytest.raises(ValueError):
        muon_orthogonal({"A": [[1.0]], "W_true": [[1.0], [2.0]]})
    with pytest.raises(ValueError):
        dpo_alignment({"phi_w": [[1.0, 2.0]], "phi_l": [[1.0]]})
    with pytest.raises(ValueError):
        leace_erasure({"H": [[1.0, 2.0], [3.0, 4.0]], "Z": [[1.0], [0.0]]})
