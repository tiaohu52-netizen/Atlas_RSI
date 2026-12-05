"""The machine obligations behind the specimen-side claims, and what they convict.

Every claim the audit found carried by a hand-written number is now carried by one
obligation in atlas_runtime.specimen_obligations: a shipped code path, a reading, an
expectation derived from the declaration or recomputed from it, a declared resolution,
and a comparison rule.  This file checks the ledger's shape, that each obligation is
closed on the shipped implementation, and -- the load-bearing half -- that each
obligation turns red when its implementation is mutated.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas_runtime import specimen_obligations as obligations
from atlas_runtime.py_discipline import tool_schema_id
from atlas_runtime.specimen_obligations import hybrid_effects, position_effect, readout_effect
from atlas_runtime.specimen_obligations.ledger import (
    MET,
    VIOLATED,
    content_digest,
    ledger,
    obligation,
    reading,
)
from atlas_runtime.specimens import instrument_check
from atlas_runtime.specimens.papers import pipelines

CLAIM_NAMES = sorted(obligations.REGISTRY)


@pytest.fixture(scope="module")
def report(tmp_path_factory):
    """One ledger run over the shipped implementation, shared by the shape checks."""
    directory = tmp_path_factory.mktemp("obligation-journal")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("ATLAS_TMPDIR", str(directory))
        return ledger(obligations.run_all(), obligations.COMMAND)


def test_every_obligation_is_locally_closed(report):
    assert report["judgment"] == MET, [row["id"] for row in report["obligations"]
                                       if row["status"] != "locally_closed"]
    assert [row["status"] for row in report["obligations"]] == ["locally_closed"] * len(CLAIM_NAMES)
    assert report["command"]


def test_the_ledger_uses_the_repository_obligation_vocabulary(report):
    assert report["schema"] == tool_schema_id("obligation_ledger")
    for row in report["obligations"]:
        assert row["schema"] == tool_schema_id("explanation_obligation")
        assert row["owner"] == "atlas_runtime.specimen_obligations"
        assert row["candidate_digest"].startswith("sha256:")
        for kind in row["required_evidence"]["observation_kinds"]:
            assert row["evidence_bindings"][kind], row["id"]
        for relation in row["required_evidence"]["comparison_relations"]:
            assert row["evidence_bindings"][relation], row["id"]
        assert row["verifier_refs"], row["id"]


def test_each_obligation_names_a_shipped_subject_and_its_command(report):
    for row in report["obligations"]:
        path, _, entry = row["subject_id"].partition(":")
        assert (ROOT / path).is_file(), row["subject_id"]
        assert entry.strip(), row["subject_id"]
        assert row["provenance"]["command"]
        assert row["provenance"]["claim_id"] == row["id"]
        for item in row["provenance"]["readings"]:
            assert item["quantity"] and item["rule"]
            assert "observed" in item and "expected" in item
            assert item["judgment"] in {"met", "violated", "unmeasurable"}


def test_the_candidate_digest_is_the_digest_of_the_readings(report):
    for row in report["obligations"]:
        assert row["candidate_digest"] == content_digest(row["provenance"]["readings"])


def test_an_unmeasured_reading_is_open_and_names_why():
    row = obligation(
        "probe.unmeasured", "probe", "measurement_identity",
        [reading("probe.value", "production_reading", "exact_rational", None, "0",
                 "the reading must be exact before it can settle the claim", "unmeasurable",
                 reason="no exact reading was produced")],
        "python -c pass")
    assert row["status"] == "open"
    assert row["unresolved"] == ["no exact reading was produced"]
    assert row["provenance"]["readings"][0]["judgment"] == "unmeasurable"


def _mutate_dispatch(monkeypatch, claim_id, field, value):
    real = pipelines.TRIPLET_DISPATCH[claim_id]

    def mutated():
        trip = real()
        trip["scores"]["scores"]["false_positive"][field] = value
        return trip

    monkeypatch.setitem(pipelines.TRIPLET_DISPATCH, claim_id, mutated)


def _mutate_gate(monkeypatch):
    """A placebo axis that does carry a term: the gate must convict the reading."""
    monkeypatch.setattr(instrument_check, "MULTILINEAR_TERMS",
                        instrument_check.MULTILINEAR_TERMS + ((("z",), "1"),))


def _mutate_g4_4(monkeypatch):
    """A structural-zero axis reported with a nonzero effect."""
    _mutate_dispatch(monkeypatch, "G4.4", "observed_effect", 1)


def _mutate_g4_1(monkeypatch):
    """A residue the summary places beyond the resolution it declares."""
    _mutate_dispatch(monkeypatch, "G4.1", "observed_effect", 0.002)


def _mutate_g6_5(monkeypatch):
    """A nuisance shift the summary places beyond the resolution it declares."""
    _mutate_dispatch(monkeypatch, "G6.5", "observed_effect", 2e-11)


def _mutate_position(monkeypatch):
    """A translation that claims to move nothing."""
    real = position_effect.position_translation.run

    def mutated(loaded, request, device):
        result = real(loaded, request, device)
        for groups in result["offsets"].values():
            for summary in groups.values():
                summary["rms_change_in_edit_effect"] = 0.0
        return result

    monkeypatch.setattr(position_effect.position_translation, "run", mutated)


def _mutate_moe(monkeypatch):
    """A load summary that reports a perfectly uniform router."""
    real = hybrid_effects.certify.moe_route_audit

    def mutated(request):
        result = real(request)
        result["normalized_load_entropy"] = 1.0
        return result

    monkeypatch.setattr(hybrid_effects.certify, "moe_route_audit", mutated)


def _mutate_dpo(monkeypatch):
    """An alignment stage that reports no margin gain at all."""
    real = hybrid_effects.studies.lifecycle_study

    def mutated(request):
        result = real(request)
        result["stages"]["dpo"]["mean_preference_margin_gain"] = 0.0
        return result

    monkeypatch.setattr(hybrid_effects.studies, "lifecycle_study", mutated)


def _mutate_zipf(monkeypatch):
    """A stream that concentrates its head exactly as much as the uniform one."""
    real = hybrid_effects.studies.zipf_surface_probe

    def mutated(request):
        result = real(request)
        result["zipf"]["head_fraction"] = 0.5
        result["uniform"]["head_fraction"] = 0.5
        result["head_concentration_delta"] = 0.0
        return result

    monkeypatch.setattr(hybrid_effects.studies, "zipf_surface_probe", mutated)


def _mutate_g3_1_shape(monkeypatch):
    """A curve whose widest width reads above the straddling peak."""
    real = pipelines.TRIPLET_DISPATCH["G3.1"]

    def mutated():
        trip = real()
        curve = trip["cases"]["pos"]["curve"]
        widest = max(row["width"] for row in curve)
        peak = max(row["empirical_excess_risk"] for row in curve if row["width"] < widest)
        for row in curve:
            if row["width"] == widest:
                row["empirical_excess_risk"] = peak + 1.0
        return trip

    monkeypatch.setitem(pipelines.TRIPLET_DISPATCH, "G3.1", mutated)


def _mutate_readout(monkeypatch):
    """A readout report whose mean square is not the one the decoded weight yields."""
    real = readout_effect.readout.compare

    def mutated(*args, **kwargs):
        metrics, per_sequence = real(*args, **kwargs)
        metrics["logit_mse"] = metrics["logit_mse"] * 2.0
        return metrics, per_sequence

    monkeypatch.setattr(readout_effect.readout, "compare", mutated)


MUTATIONS = {
    "gate_oracle_placebo_zero": _mutate_gate,
    "g4_4_exact_zero_count": _mutate_g4_4,
    "g4_1_resolution_bounded": _mutate_g4_1,
    "g6_5_resolution_bounded": _mutate_g6_5,
    "position_translation_effect": _mutate_position,
    "moe_routing_balance": _mutate_moe,
    "dpo_margin_gain": _mutate_dpo,
    "zipf_head_concentration": _mutate_zipf,
    "quantized_readout_sign_symmetry": _mutate_readout,
    "g3_1_double_descent_shape": _mutate_g3_1_shape,
}


@pytest.mark.parametrize("claim", CLAIM_NAMES)
def test_each_obligation_convicts_a_mutated_implementation(claim, monkeypatch, tmp_path):
    assert set(MUTATIONS) == set(CLAIM_NAMES)
    monkeypatch.setenv("ATLAS_TMPDIR", str(tmp_path))
    MUTATIONS[claim](monkeypatch)
    row = obligations.run(claim)
    assert row["status"] == "contradicted", row["provenance"]["readings"]
    assert row["counterexample_refs"], row["provenance"]["readings"]
    assert any(item["judgment"] == VIOLATED for item in row["provenance"]["readings"])
