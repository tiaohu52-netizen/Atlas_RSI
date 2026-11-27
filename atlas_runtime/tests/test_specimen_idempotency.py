"""Exact algebraic-law verification: idempotency certificates and negative controls."""
from fractions import Fraction

from atlas_runtime.specimens.idempotency import (
    check_bridge_roundtrip_identity,
    check_normal_form_idempotency,
    check_projection_idempotency,
    check_training_idempotency,
    classify_edit_operator_idempotency,
    law_certificate_narrative,
)


def test_normal_form_idempotency_boolean_ideal():
    """normal(normal(p)) == normal(p) exactly — one symbolic identity covers all inputs at once."""
    report = check_normal_form_idempotency(num_variables=3, degree=2, seed=7, samples=8)
    assert report["law"] == "normal_form_idempotency"
    assert report["holds"] is True
    assert report["violations"] == []
    assert report["verified_polys"] == 8


def test_projection_idempotency_measurement_language():
    """Restricting a surface to a measurement language twice equals restricting it once."""
    # a small multilinear surface over two boolean axes: f(x0,x1) = 2 + 3x0 + 5x1 + 7x0x1
    corners = {(0, 0): Fraction(2), (1, 0): Fraction(5), (0, 1): Fraction(7), (1, 1): Fraction(17)}
    report = check_projection_idempotency(corners, language_axes={0}, fixed={1: Fraction(11)})
    assert report["law"] == "projection_idempotency"
    assert report["holds"] is True
    # the projected surface: x1 fixed at 11 -> f(x0) = (2+55) + (3+77)x0 = 57 + 80 x0
    assert report["projected_corners"] == {(0,): Fraction(57), (1,): Fraction(137)}


def test_training_step_is_not_idempotent_exact_witness():
    """Negative control: the verifier must be able to say NO, with an exact readable witness."""
    report = check_training_idempotency()
    assert report["law"] == "training_step_idempotency"
    assert report["holds"] is False
    # witness: exact difference T^2(x) - T(x) as coefficients, nonzero and exact
    assert report["witness"]["nonzero_coefficients"]
    assert all(isinstance(v, str) for v in report["witness"]["nonzero_coefficients"].values())


def test_law_certificate_narrative_is_generated_from_source():
    report = check_normal_form_idempotency(num_variables=3, degree=2, seed=7, samples=4)
    text = law_certificate_narrative(report)
    assert "normal form" in text.lower()
    assert "exactly" in text.lower()
    # failure case must read differently
    negative = check_training_idempotency()
    anti = law_certificate_narrative(negative)
    assert "does not hold" in anti.lower()
    assert "witness" in anti.lower()


def test_bridge_roundtrip_and_edit_operator_idempotency_classification():
    import pytest

    multi = {
        "format": "atlas-multilinear-specimen-v1",
        "axes": ["x", "y"],
        "terms": [
            {"axes": [], "coefficient": ["2", "1"]},
            {"axes": ["x"], "coefficient": ["3", "0"]},
            {"axes": ["y"], "coefficient": ["5", "-1"]},
            {"axes": ["x", "y"], "coefficient": ["7", "2"]},
        ],
        "readout": {"leaves": []},
        "reference": {"active": []},
    }
    rt = check_bridge_roundtrip_identity(multi)
    assert rt["holds"] is True
    assert rt["corners_verified"] == 4
    assert rt["violations"] == []

    proj = classify_edit_operator_idempotency(multi, "projection", {"fixed": {"y": "3"}})
    assert proj["holds"] is True
    assert proj["details"]["outputs_checked"] == 2

    clamp = classify_edit_operator_idempotency(multi, "clamp_corner", {"corner": {"x": 1, "y": 0}})
    assert clamp["holds"] is True

    scale_non = classify_edit_operator_idempotency(multi, "scale_weights", {"factor": "3/2"})
    assert scale_non["holds"] is False
    assert scale_non["witness"]["corner_deltas_T2_minus_T"]

    scale_id = classify_edit_operator_idempotency(multi, "scale_weights", {"factor": "1"})
    assert scale_id["holds"] is True

    grad_non = classify_edit_operator_idempotency(
        multi,
        "gradient_step",
        {"learning_rate": "1/10", "samples": [{"inputs": {"x": "1", "y": "0"}, "targets": ["10", "5"], "weight": "1"}]},
    )
    assert grad_non["holds"] is False
    assert grad_non["witness"]["corner_deltas_T2_minus_T"]

    optimal = {
        "format": "atlas-multilinear-specimen-v1",
        "axes": ["x"],
        "terms": [{"axes": [], "coefficient": ["5"]}, {"axes": ["x"], "coefficient": ["0"]}],
        "readout": {"leaves": []},
        "reference": {"active": []},
    }
    grad_opt = classify_edit_operator_idempotency(
        optimal,
        "gradient_step",
        {"learning_rate": "1/10", "samples": [{"inputs": {"x": "1"}, "targets": ["5"], "weight": "2"}]},
    )
    assert grad_opt["holds"] is True
    assert grad_opt["witness"]["corner_deltas_T2_minus_T"] == {}

    zero_ax = {
        "format": "atlas-multilinear-specimen-v1",
        "axes": [],
        "terms": [{"axes": [], "coefficient": ["5"]}],
        "readout": {"leaves": []},
        "reference": {"active": []},
    }
    with pytest.raises(ValueError):
        classify_edit_operator_idempotency(zero_ax, "projection")
    with pytest.raises(ValueError):
        classify_edit_operator_idempotency(multi, "projection", {"fixed": {"z": "0"}})
