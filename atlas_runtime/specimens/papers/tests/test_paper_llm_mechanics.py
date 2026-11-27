"""Tests for LLM mechanics & quantization papers (G4.1, G4.2, G4.3a, G4.3b, G4.4)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas_runtime.specimens.papers.llm_geometry import grokking, run_g4_1_triplet, run_g4_2_triplet, superposition
from atlas_runtime.specimens.papers.llm_mechanisms import (
    induction_heads,
    llm_int8,
    rome_edit,
    run_g4_3a_triplet,
    run_g4_3b_triplet,
    run_g4_4_triplet,
)


def test_g4_1_superposition_triplet_and_dead_feature_isolation() -> None:
    report = run_g4_1_triplet()
    assert report["scores"]["qualified"] is True
    assert report["cases"]["neg"]["status"] == "rejected"
    assert report["cases"]["placebo"]["dead_max_norm_sq"] < 1e-3


def test_g4_2_grokking_triplet_fourier_concentration_and_equivariance() -> None:
    report = run_g4_2_triplet()
    assert report["scores"]["qualified"] is True
    assert report["cases"]["pos"]["val_accuracy"] >= 0.90
    assert report["cases"]["pos"]["fourier_concentration"] > 0.5
    assert report["cases"]["pos"]["equivariance_rate"] >= 0.85
    assert report["cases"]["neg"]["status"] == "rejected"
    assert report["cases"]["placebo"]["status"] == "rejected"


def test_g4_3a_induction_heads_two_hop_causal_patching_and_confounder() -> None:
    report = run_g4_3a_triplet()
    assert report["scores"]["qualified"] is True
    assert report["cases"]["pos"]["predicted_next"] == 5
    assert report["cases"]["neg"]["status"] == "rejected"


def test_g4_3b_rome_edit_preconditioning_undo_and_naive_rejection() -> None:
    report = run_g4_3b_triplet()
    assert report["scores"]["qualified"] is True
    assert report["cases"]["pos"]["undo_restore_error"] < 1e-12
    assert report["cases"]["neg"]["status"] == "rejected"
    assert report["cases"]["placebo"]["edit_fro_norm"] == 0.0


def test_g4_4_llm_int8_outlier_mixed_precision_vs_naive_argmax_collapse() -> None:
    report = run_g4_4_triplet()
    assert report["scores"]["qualified"] is True
    assert report["cases"]["pos"]["outlier_columns"] == [3]
    assert report["cases"]["neg"]["status"] == "rejected"
    assert report["cases"]["neg"]["argmax_flip_count"] > 0
    assert report["cases"]["placebo"]["outlier_columns"] == []
