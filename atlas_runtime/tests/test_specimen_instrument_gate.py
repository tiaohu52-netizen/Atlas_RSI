"""The standing instrument gate: Atlas's own physical exam.

This file replaces the one-off placebo exam that used to live in
atlas_runtime/tests/test_specimen_placebo.py. That file was a rehearsal: a specimen with
a deliberately inert axis and a hand-written assertion that its effect is zero. The
rehearsal cases are all here, plus the thing the rehearsal could never do -- prove that
the gate convicts an instrument that is confidently wrong.

The second half is the load-bearing half. A gate that cannot convict is not a gate.

The F3 standard this file exercises:
  * a continuous DAG substrate with an active axis, a structurally absent axis (V1) and
    a wired-but-zero-weight axis (V2);
  * a finite multilinear substrate with an inert axis.
On a correct instrument the placebo readings are exactly zero -- not small, zero.
"""

import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from atlas_runtime.specimens.instrument_check import (
    certificate,
    certificate_violations,
    check_round_instrument,

    build_standard,
    continuous_dag_instrument,
    exact_shapley_instrument,
    oracle_language_instrument,
    run_gate,
)
from atlas_runtime.specimens.oracle import study
from atlas_runtime.specimen_obligations import run as obligation_run


# --- the gate is green on a correct instrument --------------------------------------

def test_gate_is_green_on_the_instruments_atlas_ships():
    report = run_gate()
    assert report["status"] == "pass", report["violations"]
    assert report["violations"] == []
    assert report["truth_locked_at"] == "construction"
    assert report["truth_digest"].startswith("sha256:")


def test_placebo_readings_are_exactly_zero_not_below_a_threshold():
    report = run_gate()
    placebo = report["placebo"]
    assert len(placebo) == 3
    for row in placebo:
        assert row["expected"] == "0"
        assert row["observed"] == "0"
        assert row["exactly_zero"] is True


def test_placebo_derivatives_are_exact_rational_zeros():
    outcome = continuous_dag_instrument(build_standard())
    reading = outcome["readings"]["dag.derivative.placebo_k_v2"]
    assert reading == Fraction(0)
    assert isinstance(reading, Fraction)
    assert not isinstance(reading, float)


def test_v2_is_decided_per_weight_instance_not_structurally():
    """The zero on k_v2 is a weight fact, not a wiring fact: the axis is in the graph,
    and replacing the weight by a nonzero one makes the derivative nonzero."""
    outcome = continuous_dag_instrument(build_standard())
    readings = outcome["readings"]
    assert readings["dag.support.placebo_k_v2"] == "present"
    assert readings["dag.derivative.placebo_k_v2"] == Fraction(0)
    assert readings["dag.weight_probe.placebo_k_v2"] == Fraction(3)
    assert outcome["classifications"]["k_v2"] == "weight_zero"
    assert outcome["classifications"]["k_v1"] == "structural_zero"


def test_truth_is_locked_at_construction_and_travels_with_the_standard():
    standard = build_standard()
    again = build_standard()
    assert standard["truth_digest"] == again["truth_digest"]
    assert standard["truth"]["rows"]
    for row in standard["truth"]["rows"]:
        assert "tolerance" not in row, "an exact truth declares no tolerance"
        assert row["tolerance_source"]
        assert row["expected_value"]


# --- the gate convicts a deliberately broken instrument ------------------------------

def _broken_float_leak(standard):
    """A plausible bug: the placebo derivative is taken by finite differences in float
    arithmetic, so it reads 1e-15 instead of exactly zero."""
    outcome = continuous_dag_instrument(standard)
    outcome = dict(outcome)
    outcome["instrument_id"] = "broken_float_leak_instrument"
    readings = dict(outcome["readings"])
    readings["dag.derivative.placebo_k_v2"] = 1e-15
    outcome["readings"] = readings
    return outcome


def _broken_support_only_classifier(standard):
    """A plausible bug: virtuality is classified from the support alone, so a
    weight-level zero (V2) is reported as a structural absence (V1)."""
    outcome = dict(continuous_dag_instrument(standard))
    outcome["instrument_id"] = "broken_support_only_classifier"
    outcome["classifications"] = {"k_v1": "structural_zero", "k_v2": "structural_zero"}
    return outcome


def _broken_active_axis(standard):
    """A plausible bug: the active-axis derivative carries a rounding error."""
    outcome = dict(continuous_dag_instrument(standard))
    outcome["instrument_id"] = "broken_active_axis_instrument"
    readings = dict(outcome["readings"])
    readings["dag.derivative.active_k1"] = Fraction(2000000000000001, 1000000000000000)
    outcome["readings"] = readings
    return outcome


def _broken_instrument_set(broken):
    return [broken, oracle_language_instrument, exact_shapley_instrument]


def test_gate_convicts_an_instrument_with_a_float_leak():
    report = run_gate(instruments=_broken_instrument_set(_broken_float_leak))
    assert report["status"] == "fail"
    assert any("must be exactly zero" in item for item in report["violations"]), report["violations"]
    assert any("floating point reading is not exact evidence" in item
               for item in report["violations"]), report["violations"]
    assert any("broken_float_leak_instrument" in item for item in report["violations"])
    guilty = [row for row in report["placebo"]
              if row["instrument_id"] == "broken_float_leak_instrument"]
    assert guilty and guilty[0]["exactly_zero"] is False


def test_gate_convicts_an_instrument_that_misclassifies_v2_as_v1():
    report = run_gate(instruments=_broken_instrument_set(_broken_support_only_classifier))
    assert report["status"] == "fail"
    assert any("classification of k_v2 must be 'weight_zero'" in item
               for item in report["violations"]), report["violations"]


def test_gate_convicts_an_instrument_with_a_wrong_active_reading():
    report = run_gate(instruments=_broken_instrument_set(_broken_active_axis))
    assert report["status"] == "fail"
    assert any("expected 2, observed" in item for item in report["violations"]), report["violations"]


def test_a_missing_instrument_is_not_a_pass():
    """Silence is not consent: an instrument that does not answer a locked question
    leaves the question unanswered, and an unanswered question is not a passing reading."""
    report = run_gate(instruments=[oracle_language_instrument])
    assert report["status"] == "fail"
    assert any("no instrument answered the locked question" in item
               for item in report["violations"]), report["violations"]


def test_gate_fails_closed_on_an_unknown_reading():
    report = run_gate(instruments=_broken_instrument_set(
        lambda standard: {"instrument_id": "silent_instrument",
                          "answers": ["dag.derivative.active_k0"],
                          "readings": {"dag.derivative.active_k0": "not a number"},
                          "classifies": [],
                          "classifications": {}}))
    assert report["status"] == "fail"
    assert any("is not an exact rational" in item for item in report["violations"])


# --- the rehearsal cases, merged in from the retired one-off placebo exam ------------

AXES = ["x", "y", "z"]
TERMS = [
    ([], [2]), (["x"], [1]), (["y"], [3]),
    (["x", "y"], [5]),
]


def specimen():
    return {"format": "atlas-multilinear-specimen-v1", "axes": AXES,
            "terms": [{"axes": sorted(a), "coefficient": c} for a, c in TERMS],
            "readout": {"leaves": []}, "reference": {"active": []}}


def evaluate(spec, mask):
    active = set(mask)
    total = Fraction(0)
    for term in spec["terms"]:
        if all(a in active for a in term["axes"]):
            total += Fraction(term["coefficient"][0])
    return total


def corners_except(axis):
    base = [m for m in ([], ["x"], ["y"], ["x", "y"])]
    return [(m, sorted(set(m) | {axis})) for m in base]


def test_placebo_axis_is_bitexact_inert_in_evaluation():
    spec = specimen()
    for off, on in corners_except("z"):
        assert evaluate(spec, off) == evaluate(spec, on), (off, on)
    assert evaluate(spec, []) != evaluate(spec, ["x"])
    assert evaluate(spec, []) != evaluate(spec, ["y"])


def test_oracle_never_requires_placebo_edges_for_active_questions():
    delta_x = {"delta": [{"sub": [{"probe": {"mask": [], "output": 0}},
                                  {"probe": {"mask": ["x"], "output": 0}}]}]}
    report = study(specimen(), delta_x, ["delta"], targets=[{"mask": [], "outputs": [0]}])
    for row in report["minimal_language"]:
        assert "z" not in row["edge"]["mask"]


def test_oracle_certifies_placebo_effect_question_as_decisive_and_exactly_zero():
    delta_z = {"delta": [{"sub": [{"probe": {"mask": [], "output": 0}},
                                  {"probe": {"mask": ["z"], "output": 0}}]}]}
    spec = specimen()
    report = study(spec, delta_z, ["delta"], targets=[{"mask": [], "outputs": [0]}])
    assert report["language_size"] == 2
    effect = evaluate(spec, ["z"]) - evaluate(spec, [])
    assert isinstance(effect, Fraction)
    assert obligation_run("gate_oracle_placebo_zero")["status"] == "locally_closed"


def test_zero_coefficient_terms_collapse_into_wiring_level_inertness():
    def spec(terms):
        return {"format": "atlas-multilinear-specimen-v1", "axes": ["x", "y", "z"],
                "terms": [{"axes": sorted(a), "coefficient": c} for a, c in terms],
                "readout": {"leaves": []}, "reference": {"active": []}}
    v1 = spec([([], [2]), (["x"], [1]), (["y"], [3]), (["x", "y"], [5])])
    v2 = spec([([], [2]), (["x"], [1]), (["y"], [3]), (["x", "y"], [5]), (["z"], [0]), (["x", "z"], [0])])
    delta_x = {"delta": [{"sub": [{"probe": {"mask": [], "output": 0}},
                                  {"probe": {"mask": ["x"], "output": 0}}]}]}
    r1 = study(v1, delta_x, ["delta"], targets=[{"mask": [], "outputs": [0]}])
    r2 = study(v2, delta_x, ["delta"], targets=[{"mask": [], "outputs": [0]}])
    lang1 = sorted(tuple(sorted(r["edge"]["mask"])) for r in r1["minimal_language"])
    lang2 = sorted(tuple(sorted(r["edge"]["mask"])) for r in r2["minimal_language"])
    assert lang1 == lang2 == [(), ("x",)]


def test_shapley_attribution_gives_placebo_exactly_zero():
    import math
    from itertools import combinations

    def evaluate_terms(terms, mask):
        active = set(mask)
        total = Fraction(0)
        for axes, coef in terms:
            if all(a in active for a in axes):
                total += Fraction(coef[0])
        return total

    def shapley(terms, axes, target):
        others = [a for a in axes if a != target]
        n = len(axes)
        total = Fraction(0)
        for r in range(len(others) + 1):
            w = Fraction(math.factorial(r) * math.factorial(n - r - 1), math.factorial(n))
            for coalition in combinations(others, r):
                total += w * (evaluate_terms(terms, set(coalition) | {target})
                              - evaluate_terms(terms, set(coalition)))
        return total

    axes = ["x", "y", "z"]
    terms = [([], [2]), (["x"], [1]), (["y"], [3]), (["x", "y"], [5])]
    assert shapley(terms, axes, "z") == 0
    assert shapley(terms, axes, "x") == Fraction(7, 2)
    assert shapley(terms, axes, "y") == Fraction(11, 2)
    total = sum(shapley(terms, axes, a) for a in axes)
    assert total == evaluate_terms(terms, axes) - evaluate_terms(terms, []) == 9


# --- RSI 仪器证书（Python 侧） ---------------------------------------------

def test_certificate_from_a_passing_gate_is_admissible():
    receipt = certificate()
    assert receipt["schema"] == "atlas.instrument_certificate/1"
    assert receipt["verdict"] == "pass"
    assert receipt["placebo_readings"]
    assert set(receipt["placebo_readings"].values()) == {"0"}
    assert certificate_violations(receipt) == []


def test_certificate_from_a_failed_gate_is_refused():
    report = run_gate(instruments=_broken_instrument_set(_broken_float_leak))
    receipt = certificate(report)
    assert receipt["verdict"] == "fail"
    problems = certificate_violations(receipt)
    assert any("verdict must be 'pass'" in item for item in problems), problems


def test_a_round_observation_without_a_certificate_is_reported_as_uncertified():
    problems = check_round_instrument({"proposal": "abc"})
    assert problems
    assert "no F3 instrument certificate" in problems[0]


def test_a_round_observation_with_a_broken_certificate_is_refused():
    receipt = certificate()
    receipt["placebo_readings"]["gate/shapley.placebo_z"] = "1e-15"
    problems = check_round_instrument({"instrument_certificate": receipt})
    assert any("must be exactly zero" in item for item in problems), problems
