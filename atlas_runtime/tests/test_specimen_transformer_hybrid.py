"""Tests for the unified Micro Transformer hybrid specimen and worker.specimen_transformer."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
for extra in (ROOT, ROOT / "python"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from atlas_runtime.specimens.transformer_hybrid import (
    MicroTransformerConfig,
    certify_hybrid_margin,
    four_axis_response_study,
    lifecycle_study,
    moe_route_audit,
    rollout,
    zipf_surface_probe,
)
from worker_op_specimen_transformer import op_specimen_transformer, operation_modes
from atlas_runtime.specimen_obligations import run as obligation_run
from worker_protocol import schema_id


def test_rollout_kv_cache_parity_and_fail_closed() -> None:
    res = rollout({"prompt_tokens": [1, 3, 5], "steps": 4, "seed": 11})
    assert res["status"] == "ready"
    assert len(res["generated_tokens"]) == 4
    assert res["kv_cache_parity_error"] <= 1e-12
    assert len(res["step_logit_margins"]) == 4

    with pytest.raises(ValueError, match="non-empty prompt_tokens"):
        rollout({"prompt_tokens": []})


def test_hybrid_margin_certification_three_state_soundness() -> None:
    # Tiny perturbation must be P1-certified discrete rollout invariant
    cert = certify_hybrid_margin({"prompt_tokens": [1, 2, 4], "eps": 1e-5, "steps": 2, "seed": 42})
    assert cert["status"] == "certified"
    assert cert["precision"] == "P1"
    assert cert["discrete_rollout_invariant"] is True
    assert cert["margin_to_flip_headroom"] > 0.0
    assert cert["flip_witness"] is None

    # Large perturbation must yield P0 concrete discrete token-flip witness
    ref = certify_hybrid_margin({"prompt_tokens": [1, 2, 4], "eps": 0.45, "steps": 2, "seed": 42, "probes": 24})
    assert ref["status"] == "refuted"
    assert ref["precision"] == "P0"
    assert ref["discrete_rollout_invariant"] is False
    witness = ref["flip_witness"]
    assert witness is not None
    assert witness["base_token"] != witness["flipped_token"]

    # Intermediate ambiguous perturbation without flip -> honest P3 undetermined
    ambig = certify_hybrid_margin({"prompt_tokens": [1, 2, 4], "eps": 0.04, "steps": 2, "seed": 42, "probes": 0})
    if ambig["flip_witness"] is None and ambig["sound_margin_shrink_bound"] >= ambig["min_logit_margin"]:
        assert ambig["status"] == "undetermined"
        assert ambig["precision"] == "P3"


def test_moe_routing_lifecycle_and_zipf_surface() -> None:
    # Balanced MoE vs tight-capacity drop rejection
    balanced = moe_route_audit(
        {"config": {"moe_num_experts": 4, "moe_top_k": 2, "moe_capacity": 20}, "prompt_tokens": [0, 1, 2, 3]}
    )
    assert balanced["status"] == "ready"
    assert balanced["dropped_routes"] == 0

    overflow = moe_route_audit(
        {
            "config": {"moe_num_experts": 4, "moe_top_k": 2, "moe_capacity": 1},
            "prompt_tokens": [0, 1, 2, 3, 4],
            "max_dropped_routes": 0,
        }
    )
    assert overflow["status"] == "rejected"
    assert overflow["dropped_routes"] > 0

    # Same-specimen 4-stage lifecycle
    lc = lifecycle_study({"sft_steps": 6, "dpo_steps": 5})
    assert lc["status"] == "ready"
    assert lc["specimen_revisions"] == 2
    assert lc["stages"]["sft"]["sft_nll"] < lc["stages"]["base"]["sft_nll"]

    # Zipf concentration vs uniform
    zipf = zipf_surface_probe({"zipf_exponent": 1.6, "num_sequences": 40})
    assert zipf["status"] == "ready"


def test_worker_specimen_transformer_all_modes() -> None:
    report_schema = schema_id("specimen_operator_report")
    assert set(operation_modes) == {"rollout", "hybrid_certify", "moe_route", "lifecycle", "zipf_probe", "four_axis"}
    cases = [
        {"action": "rollout", "prompt_tokens": [0, 2], "steps": 2, "output_contract": report_schema},
        {"action": "hybrid_certify", "prompt_tokens": [1, 2, 4], "eps": 1e-5, "output_contract": report_schema},
        {"action": "moe_route", "output_contract": report_schema},
        {"action": "lifecycle", "output_contract": report_schema},
        {"action": "zipf_probe", "output_contract": report_schema},
        {"action": "four_axis", "output_contract": report_schema},
    ]
    for req in cases:
        res = op_specimen_transformer(None, req)
        out = res[0]["done"]["output"]
        assert out["schema"] == report_schema
        assert out["value"]["family"] == "transformer_hybrid"


def test_four_axis_response_cells_paired_and_comparable() -> None:
    study = four_axis_response_study(seed=42)
    assert study["status"] == "ready"
    assert study["paired"] is True and study["comparable"] is True
    assert set(study["cells"]) == {"corpus", "task", "training", "internal_change"}
    assert study["cells"]["internal_change"]["edit"]["revision"] == 1
    assert study["cells"]["internal_change"]["delta_nll"] != 0.0


def test_the_hybrid_effect_obligations_are_locally_closed() -> None:
    for claim in ("moe_routing_balance", "dpo_margin_gain", "zipf_head_concentration"):
        assert obligation_run(claim)["status"] == "locally_closed", claim
