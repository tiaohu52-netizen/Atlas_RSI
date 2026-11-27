"""End-to-end suite tests for all 25 paper claims, 9 cross-task pipelines, and Worker modes."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
for extra in (ROOT, ROOT / "python"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from atlas_runtime.native_context import AtlasContext
from atlas_runtime.specimens.papers.pipelines import compose_pipeline, run_all_papers
from atlas_runtime.specimens.papers.registry import claim_specs, get_claim, paper_registry
from worker_protocol import mode_index, operation_index, schema_id


def test_registry_has_25_separated_claims_and_zero_pending() -> None:
    reg = paper_registry()
    assert reg["count"] == 23
    assert reg["claim_count"] == 25
    claims = claim_specs()
    assert {c["claim_id"] for c in claims} == {
        "G1.1", "G1.2", "G2.1", "G2.2", "G3.1", "G3.2a", "G3.2b", "G3.3", "G3.4",
        "G4.1", "G4.2", "G4.3a", "G4.3b", "G4.4",
        "G5.1", "G5.2", "G5.3", "G5.4", "G5.5", "G5.6",
        "G6.1", "G6.2", "G6.3", "G6.4", "G6.5",
    }
    assert all(not g["pending_methods"] for g in reg["groups"])
    assert get_claim("G3.2a")["method"] == "ntk"
    assert get_claim("G4.3b")["method"] == "rome_edit"
    assert get_claim("G5.4")["method"] == "lipschitz_margin"
    assert get_claim("G6.1")["method"] == "sae_recovery"
    assert get_claim("G6.5")["method"] == "leace_erasure"


def test_all_25_papers_pass_gauntlet_with_zero_false_positives() -> None:
    suite = run_all_papers()
    assert suite["status"] == "ready"
    assert suite["total_claims"] == 25
    assert suite["qualified_claims"] == 25
    assert suite["false_positives_total"] == 0
    for row in suite["summary"]:
        assert row["qualified"] is True, row
        assert row["recovery_qualified"] is True, row
        assert row["rejection_clean"] is True, row
        assert row["false_positive_count"] == 0, row
        assert row["reuse_qualified"] is True, row


def test_cross_task_multi_paper_composition_pipelines() -> None:
    p1 = compose_pipeline("ridge_to_bv_and_conformal", {"train_samples": 18, "features": 4, "alpha": 0.1})
    assert p1["status"] == "ready"
    assert p1["stages"]["G1.2_ridge"]["status"] == "ready"
    assert p1["stages"]["G2.2_bias_variance"]["status"] == "ready"
    assert p1["stages"]["G3.4_split_conformal"]["status"] == "ready"

    p2 = compose_pipeline("xor_lift_to_pac")
    assert p2["status"] == "ready"
    assert p2["stages"]["G1.1_deg1"]["status"] == "rejected"
    assert p2["stages"]["G1.1_deg2_lifted"]["status"] == "ready"
    assert p2["stages"]["G2.1_pac_under_n"]["status"] == "undetermined"
    assert p2["stages"]["G2.1_pac_certified"]["status"] == "ready"

    p3 = compose_pipeline("rome_edit_to_int8_audit")
    assert p3["status"] == "ready"
    assert p3["stages"]["G4.3b_rome_edit"]["status"] == "ready"
    assert p3["stages"]["G4.4_mixed_int8"]["status"] == "ready"

    p4 = compose_pipeline("chinchilla_to_lora_budget")
    assert p4["status"] == "ready"
    assert p4["stages"]["G5.1_scaling"]["status"] == "ready"
    assert p4["stages"]["G5.2_lora"]["status"] == "ready"
    assert p4["stages"]["G4.4_mixed_int8"]["status"] == "ready"

    p5 = compose_pipeline("flash_attn_to_lipschitz_audit")
    assert p5["status"] == "ready"
    assert p5["stages"]["G5.3_flash_attention"]["status"] == "ready"
    assert p5["stages"]["G5.4_lipschitz_envelope"]["status"] == "ready"

    p6 = compose_pipeline("dpsgd_to_neural_collapse")
    assert p6["status"] == "ready"
    assert p6["stages"]["G5.6_dp_sgd"]["status"] == "ready"
    assert p6["stages"]["G5.5_neural_collapse"]["status"] == "ready"

    p7 = compose_pipeline("superposition_to_sae_disentangle")
    assert p7["status"] == "ready"
    assert p7["stages"]["G4.1_superposition"]["status"] == "ready"
    assert p7["stages"]["G6.1_sae_recovery"]["status"] == "ready"

    p8 = compose_pipeline("rome_to_leace_erasure")
    assert p8["status"] == "ready"
    assert p8["stages"]["G4.3b_rome_edit"]["status"] == "ready"
    assert p8["stages"]["G6.5_leace_erasure"]["status"] == "ready"

    p9 = compose_pipeline("dpo_to_rmsnorm_stability")
    assert p9["status"] == "ready"
    assert p9["stages"]["G6.4_dpo_alignment"]["status"] == "ready"
    assert p9["stages"]["G6.2_rmsnorm_stability"]["status"] == "ready"


def test_worker_extended_actions_and_all_modes_discoverable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import worker_op_paper_gauntlet as mod
    from atlas_runtime.derivation_program import catalog_operations

    store_dir = tmp_path / "store"
    monkeypatch.setenv("ATLAS_STORE", str(store_dir))

    class FakeWorker:
        def atlas_context(self) -> AtlasContext:
            return AtlasContext(store_root=str(store_dir), workspace=str(ROOT))

    contract = schema_id("specimen_operator_report")

    call_res = mod.op_paper_gauntlet(
        FakeWorker(),
        {
            "op": "paper_gauntlet",
            "action": "call",
            "method": "induction_heads",
            "params": {"tokens": [3, 8, 9, 2, 3], "vocab_size": 12, "target_token": 8},
            "output_contract": contract,
            "persist_to_store": True,
        },
    )[0]["done"]["output"]["value"]
    assert call_res["reading"]["predicted_next"] == 8
    ctx = AtlasContext(store_root=str(store_dir), workspace=str(ROOT))
    assert ctx.get_json(call_res["artifact_ref"]["digest"])["method"] == "induction_heads"

    rp = mod.op_paper_gauntlet(
        FakeWorker(), {"op": "paper_gauntlet", "action": "run_paper", "paper_id": "G5.4", "output_contract": contract}
    )[0]["done"]["output"]["value"]
    assert rp["scores"]["qualified"] is True

    comp = mod.op_paper_gauntlet(
        FakeWorker(), {"op": "paper_gauntlet", "action": "compose", "pipeline": "flash_attn_to_lipschitz_audit", "output_contract": contract}
    )[0]["done"]["output"]["value"]
    assert comp["composed"]["status"] == "ready"

    rows = operation_index(discovery=True)
    indexed = catalog_operations([], set(), [*rows, *mode_index(rows)])
    for mode in ("run_triplet", "fit", "bias_variance", "registry", "call", "run_paper", "run_all", "compose", "native_parity"):
        assert indexed[f"worker_mode:paper_gauntlet/{mode}"]["automatic"] is True
    assert indexed["worker_mode:specimen_bridge/idempotency_certificate"]["automatic"] is True


def test_specimen_bridge_idempotency_certificate_and_edit_classification() -> None:
    import worker_op_specimen_bridge as bridge_mod

    specimen = {
        "format": "atlas-multilinear-specimen-v1",
        "axes": ["x", "y"],
        "terms": [
            {"axes": [], "coefficient": ["1"]},
            {"axes": ["x"], "coefficient": ["2"]},
            {"axes": ["y"], "coefficient": ["-1"]},
            {"axes": ["x", "y"], "coefficient": ["3"]},
        ],
        "readout": {"leaves": []},
        "reference": {"active": []},
    }
    contract = schema_id("specimen_operator_report")
    clamp_rep = bridge_mod.op_specimen_bridge(
        None,
        {
            "op": "specimen_bridge",
            "action": "idempotency_certificate",
            "specimen": specimen,
            "operator_kind": "clamp_corner",
            "params": {"corner": {"x": 1, "y": 1}, "target": ["9"]},
            "output_contract": contract,
        },
    )[0]["done"]["output"]["value"]
    assert clamp_rep["roundtrip"]["holds"] is True
    assert clamp_rep["roundtrip"]["corners_verified"] == 4
    assert clamp_rep["operator_idempotency"]["holds"] is True
    assert clamp_rep["operator_idempotency"]["expected_idempotent"] is True

    scale_rep = bridge_mod.op_specimen_bridge(
        None,
        {
            "op": "specimen_bridge",
            "action": "idempotency_certificate",
            "specimen": specimen,
            "operator_kind": "scale_weights",
            "params": {"factor": "2"},
            "output_contract": contract,
        },
    )[0]["done"]["output"]["value"]
    assert scale_rep["roundtrip"]["holds"] is True
    assert scale_rep["operator_idempotency"]["holds"] is False
    assert scale_rep["operator_idempotency"]["expected_idempotent"] is False
    assert scale_rep["operator_idempotency"]["witness"]["corner_deltas_T2_minus_T"]
