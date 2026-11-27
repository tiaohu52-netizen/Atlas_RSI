"""Tests for Wave-2 papers: G5.1 Scaling Laws, G5.2 LoRA, G5.3 FlashAttention."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas_runtime.specimens.papers.llm_scaling_lora_attn import (
    run_g5_1_triplet,
    run_g5_2_triplet,
    run_g5_3_triplet,
)


def test_g5_1_chinchilla_scaling_laws_triplet() -> None:
    report = run_g5_1_triplet()
    assert report["scores"]["qualified"] is True
    assert report["cases"]["pos"]["loss_gain_vs_skewed"] > 0.02
    assert report["cases"]["neg"]["status"] == "rejected"
    assert report["cases"]["placebo"]["loss_gain_vs_skewed"] == 0.0


def test_g5_2_lora_eckart_young_rank_bound_triplet() -> None:
    report = run_g5_2_triplet()
    assert report["scores"]["qualified"] is True
    assert report["cases"]["pos"]["relative_error"] <= 0.05
    assert report["cases"]["neg"]["status"] == "rejected"
    assert report["cases"]["neg"]["eckart_young_lower_bound"] > 1.5
    assert report["cases"]["placebo"]["adapter_frobenius_norm"] == 0.0


def test_g5_3_flash_attention_tiled_equivalence_and_scaling_triplet() -> None:
    report = run_g5_3_triplet()
    assert report["scores"]["qualified"] is True
    assert report["cases"]["pos"]["max_output_diff"] < 1e-12
    assert report["cases"]["neg"]["status"] == "rejected"
    assert report["cases"]["neg_broken_tile"]["status"] == "rejected"
    assert report["cases"]["placebo"]["causal_future_leak"] == 0.0
