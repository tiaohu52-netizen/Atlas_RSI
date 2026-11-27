"""End-to-end tests for newly exposed fictional-model Worker ops and planner eligibility."""

from __future__ import annotations

import os
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "python"))

from python.worker_op_specimen_bridge import op_specimen_bridge
from python.worker_op_specimen_epistemic import op_specimen_epistemic
from python.worker_op_specimen_language import op_specimen_language


BASE_SPECIMEN = {
    "format": "atlas-multilinear-specimen-v1",
    "axes": ["x", "y"],
    "terms": [
        {"axes": [], "coefficient": [2]},
        {"axes": ["x"], "coefficient": [1]},
        {"axes": ["y"], "coefficient": [3]},
        {"axes": ["x", "y"], "coefficient": [5]},
    ],
    "readout": {"leaves": []},
    "reference": {"active": []},
}


def test_specimen_worker_ops_are_planner_eligible():
    from atlas_runtime.derivation_program import catalog_operations
    from worker_protocol import mode_index, operation_index, worker_ops

    ops = set(worker_ops())
    for expected in (
        "specimen_operator",
        "specimen_oracle",
        "specimen_polynomial_operator",
        "specimen_bridge",
        "specimen_language",
        "specimen_epistemic",
    ):
        assert expected in ops

    rows = operation_index(discovery=True)
    catalog = catalog_operations([], set(), [*rows, *mode_index(rows)])
    for expected in (
        "worker:specimen_operator",
        "worker:specimen_oracle",
        "worker:specimen_polynomial_operator",
        "worker:specimen_bridge",
        "worker:specimen_language",
        "worker:specimen_epistemic",
        "worker_mode:specimen_bridge/monomial_lift_equivalence",
        "worker_mode:specimen_language/minimal_language",
        "worker_mode:specimen_epistemic/rsi_calibration",
    ):
        assert expected in catalog, f"missing {expected}"
        assert catalog[expected]["automatic"] is True, f"{expected} should be automatic"


def test_specimen_bridge_parametric_revision_and_training_cert():
    p_res = op_specimen_bridge(
        None,
        {
            "action": "to_parametric",
            "specimen": BASE_SPECIMEN,
            "provenance": {
                "source_id": "toy-model",
                "source_revision": "r1",
                "transformation": "revision-invariant:bridge-v1",
                "equivalence_language": ["x", "y"],
            },
        },
    )[0]["done"]["output"]["value"]
    decl = p_res["declaration"]
    vals = p_res["values"]
    assert decl["format"] == "atlas-parametric-polynomial-specimen-v1"
    assert p_res["evidence"]["level"] == "P0"

    m_res = op_specimen_bridge(
        None,
        {"action": "to_multilinear", "declaration": decl, "values": vals},
    )[0]["done"]["output"]["value"]
    assert m_res["specimen"]["format"] == "atlas-multilinear-specimen-v1"
    assert len(m_res["specimen"]["terms"]) == 4

    updated_vals = dict(vals)
    first_param = decl["parameters"][0]
    updated_vals[first_param] = "9/2"
    rev_ok = op_specimen_bridge(
        None,
        {
            "action": "execute_revision",
            "declaration": decl,
            "new_revision": "r2",
            "new_parameter_values": updated_vals,
        },
    )[0]["done"]["output"]["value"]
    assert rev_ok["revision"]["status"] == "carried-over"
    assert rev_ok["evidence"]["level"] == "P0"

    non_inv = dict(decl)
    non_inv["provenance"] = {**decl["provenance"], "transformation": "fitted:r1"}
    rev_refused = op_specimen_bridge(
        None,
        {
            "action": "execute_revision",
            "declaration": non_inv,
            "new_revision": "r2",
            "new_parameter_values": updated_vals,
        },
    )[0]["done"]["output"]["value"]
    assert rev_refused["revision"]["status"] == "refused"
    assert rev_refused["evidence"]["level"] == "P4"

    cert = op_specimen_bridge(
        None,
        {
            "action": "training_certificate",
            "specimen": BASE_SPECIMEN,
            "train": {
                "kind": "gradient_step",
                "learning_rate": "1/2",
                "samples": [{"inputs": {"x": "1", "y": "0"}, "targets": ["4"]}],
            },
            "steps": 1,
        },
    )[0]["done"]["output"]["value"]
    assert cert["certificate"]["format"] == "atlas-specimen-training-certificate-v1"
    assert len(cert["certificate"]["rows"]) == 4

    idem = op_specimen_bridge(
        None,
        {
            "action": "idempotency_certificate",
            "specimen": BASE_SPECIMEN,
            "operator_kind": "clamp_corner",
            "params": {"corner": {"x": 1, "y": 1}, "target": ["9"]},
        },
    )[0]["done"]["output"]["value"]
    assert idem["roundtrip"]["holds"] is True
    assert idem["operator_idempotency"]["holds"] is True
    assert idem["evidence"]["level"] == "P0"

    idem_scale = op_specimen_bridge(
        None,
        {
            "action": "idempotency_certificate",
            "specimen": BASE_SPECIMEN,
            "operator_kind": "scale_weights",
            "params": {"factor": "2"},
        },
    )[0]["done"]["output"]["value"]
    assert idem_scale["operator_idempotency"]["holds"] is False
    assert idem_scale["operator_idempotency"]["witness"]["corner_deltas_T2_minus_T"]


def test_specimen_bridge_monomial_lift_and_pwl_islands():
    left_poly_sys = {
        "dim": 2,
        "degree": 2,
        "initial": {"s": ["1", "0"]},
        "transitions": {"step": [["1", "1"], ["0", "1"]]},
        "readout": {"q": [{"powers": [2, 0], "value": "1"}, {"powers": [0, 2], "value": "1"}]},
    }
    right_same = dict(left_poly_sys)
    eq = op_specimen_bridge(
        None,
        {"action": "monomial_lift_equivalence", "left": left_poly_sys, "right": right_same},
    )[0]["done"]["output"]["value"]
    assert eq["equivalence"]["status"] == "equivalent"
    assert eq["lifted_dimensions"]["left"] == 6
    assert eq["evidence"]["level"] == "P0"

    right_diff = {
        **left_poly_sys,
        "readout": {"q": [{"powers": [2, 0], "value": "1"}, {"powers": [0, 2], "value": "2"}]},
    }
    neq = op_specimen_bridge(
        None,
        {"action": "monomial_lift_equivalence", "left": left_poly_sys, "right": right_diff},
    )[0]["done"]["output"]["value"]
    assert neq["equivalence"]["status"] == "different"

    pwl_a = {
        "dim": 2,
        "guard": ["1", "0"],
        "threshold": "2",
        "branches": [[["1", "0"], ["0", "1"]], [["1", "1"], ["0", "1"]]],
        "readout": ["1", "0"],
        "initial": ["0", "1"],
    }
    pwl_b = {
        **pwl_a,
        "branches": [[["2", "0"], ["0", "1"]], [["1", "1"], ["0", "1"]]],
    }
    pwl_out = op_specimen_bridge(
        None,
        {"action": "pwl_bounded_equivalence", "left": pwl_a, "right": pwl_b, "alphabet": ["1", "2"], "horizon": 2},
    )[0]["done"]["output"]["value"]
    assert pwl_out["bounded_equivalence"]["equivalent"] is False
    assert pwl_out["evidence"]["level"] == "P0"


def test_specimen_language_and_epistemic_gating():
    circle_constraint = [
        {"powers": [2, 0], "value": "1"},
        {"powers": [0, 2], "value": "1"},
        {"powers": [0, 0], "value": "-1"},
    ]
    x_sq = [{"powers": [2, 0], "value": "1"}]

    ml = op_specimen_language(
        None,
        {
            "action": "minimal_language",
            "variables": ["x", "y"],
            "constraints": [circle_constraint],
            "question": x_sq,
        },
    )[0]["done"]["output"]["value"]
    assert ml["minimal"]["minimal_size"] == 1
    assert ml["minimal"]["unique"] is False

    indep = op_specimen_language(
        None,
        {
            "action": "intrinsic_independence",
            "variables": ["x", "y"],
            "constraints": [[{"powers": [1, 0], "value": "1"}, {"powers": [0, 0], "value": "-1"}]],
            "question": x_sq,
            "var_index": 0,
        },
    )[0]["done"]["output"]["value"]
    assert indep["independence"]["independent"] is True

    pure_xor_specimen = {
        "format": "atlas-multilinear-specimen-v1",
        "axes": ["a", "b", "c"],
        "terms": [
            {"axes": [], "coefficient": [0]},
            {"axes": ["a", "b"], "coefficient": [3]},
        ],
        "readout": {"leaves": []},
        "reference": {"active": []},
    }
    inter = op_specimen_language(
        None,
        {"action": "attribute_interaction", "source": pure_xor_specimen, "group": ["a", "b", "c"]},
    )[0]["done"]["output"]["value"]
    assert inter["participants"] == ["a", "b"]
    assert inter["report"]["status"] == "attributed"

    low_ev = {"format": "atlas-leveled-evidence-v1", "level": "P3", "payload": {"x": 1}, "provenance": "sim"}
    rejected = op_specimen_language(
        None,
        {"action": "epistemic_certify", "evidence": low_ev, "claim_level": "P0", "context": "unit-test"},
    )
    assert "error" in rejected[0]
    assert rejected[0]["error"]["type"] == "EpistemicLevelConfusion"


def test_specimen_epistemic_calibration_intervention_and_formula_eval():
    cal = op_specimen_epistemic(
        None,
        {
            "action": "rsi_calibration",
            "drift_levels": ["0", "1/2", "1"],
            "gap_levels": ["0", "1"],
            "harm_threshold": "1/2",
            "drift_harm_slope": "1",
            "unmeasured_levels": ["0", "1"],
            "seed_guard": {"first_gap": "1/2"},
            "max_final_drift": "3/4",
        },
    )[0]["done"]["output"]["value"]
    assert cal["calibration"]["total"] == 12
    assert cal["calibration"]["counts"]["fa"] > 0

    ctrl = op_specimen_epistemic(
        None,
        {
            "action": "intervention_control",
            "control": {"a": "2", "b": "1"},
            "intervened": {"a": "6", "b": "5"},
            "k": "3",
            "xs": ["1", "2"],
        },
    )[0]["done"]["output"]["value"]
    assert ctrl["decomposition"]["decomposition_exact"] is True

    atlas_bin = ROOT / "target" / "debug" / ("atlas.exe" if os.name == "nt" else "atlas")
    if atlas_bin.is_file():
        feval = op_specimen_epistemic(
            None,
            {"action": "atlas_formula_eval", "formula": "atlas.add", "inputs": {"x": 2.0, "y": 5.0}},
        )[0]["done"]["output"]["value"]
        assert feval["evaluation"]["status"] == "ok"
        assert feval["evaluation"]["outputs"][0]["value"] == 7.0
