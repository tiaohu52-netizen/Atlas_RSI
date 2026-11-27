"""Placebo-dimension calibration exams: instruments must report exactly nothing for inert axes.

A placebo axis is declared in the specimen interface but appears in no term — it is inert
by construction, and the ground truth of its inertness is certain (not estimated). This makes
the specimen a calibration standard: any instrument that reports a nonzero effect, a required
measurement, or a broken symmetry along the placebo axis is guilty — with no appeal to
"maybe the dependence is real but tiny". Negative controls for measurement science itself.
"""

import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from atlas_runtime.specimens.oracle import study

AXES = ["x", "y", "z"]
# z is the deliberate placebo axis: it appears in the interface but in no term.
TERMS = [
    ([], [2]), (["x"], [1]), (["y"], [3]),
    (["x", "y"], [5]),
]


def specimen():
    return {"format": "atlas-multilinear-specimen-v1", "axes": AXES,
            "terms": [{"axes": sorted(a), "coefficient": c} for a, c in TERMS],
            "readout": {"leaves": []}, "reference": {"active": []}}


def evaluate(spec, mask):
    """Exact multilinear corner evaluation: a term contributes iff its axes are all active."""
    active = set(mask)
    total = Fraction(0)
    for term in spec["terms"]:
        if all(a in active for a in term["axes"]):  # all() of the constant term's empty axes is True
            total += Fraction(term["coefficient"][0])  # width-1 specimen: output 0
    return total


def corners_except(axis):
    base = [m for m in ([], ["x"], ["y"], ["x", "y"])]
    return [(m, sorted(set(m) | {axis})) for m in base]


def test_placebo_axis_is_bitexact_inert_in_evaluation():
    spec = specimen()
    for off, on in corners_except("z"):
        assert evaluate(spec, off) == evaluate(spec, on), (off, on)
    # the control: x and y must NOT be inert — the exam would be vacuous otherwise
    assert evaluate(spec, []) != evaluate(spec, ["x"])
    assert evaluate(spec, []) != evaluate(spec, ["y"])


def test_oracle_never_requires_placebo_edges_for_active_questions():
    delta_x = {"delta": [{"sub": [{"probe": {"mask": [], "output": 0}},
                                  {"probe": {"mask": ["x"], "output": 0}}]}]}
    report = study(specimen(), delta_x, ["delta"], targets=[{"mask": [], "outputs": [0]}])
    for row in report["minimal_language"]:
        assert "z" not in row["edge"]["mask"]


def test_oracle_certifies_placebo_effect_question_as_decisive_and_exactly_zero():
    """The calibration exam proper: ask the instrument for the effect of the placebo axis.
    The measurement question is well-posed (decisive, 2-edge language), and evaluating that
    very conclusion on the true specimen yields exactly zero — not small, zero. An instrument
    reporting anything else here is broken by construction certainty."""
    delta_z = {"delta": [{"sub": [{"probe": {"mask": [], "output": 0}},
                                  {"probe": {"mask": ["z"], "output": 0}}]}]}
    spec = specimen()
    report = study(spec, delta_z, ["delta"], targets=[{"mask": [], "outputs": [0]}])
    assert report["language_size"] == 2
    effect = evaluate(spec, ["z"]) - evaluate(spec, [])
    assert effect == 0
    assert isinstance(effect, Fraction)  # exact rational zero, not float noise

def test_zero_coefficient_terms_collapse_into_wiring_level_inertness():
    """Taxonomy finding: at the exact-multilinear level, weight-level virtuality (V2: term
    present, coefficient zero) is indistinguishable from wiring-level virtuality (V1: term
    absent) — the oracle returns the identical minimal language for both. Exact arithmetic
    annihilates zero-weight wires entirely, so the V1/V2 distinction has no finite-level
    substrate: it exists only where wiring is preserved separately from values (the
    continuous DAG, where x*0 remains a node mentioning x)."""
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
    """Attribution instrument exam: exact Shapley attribution on the placebo specimen must
    assign the inert axis exactly zero — and the active axes must share the interaction term
    correctly (5xy split as 5/2 each), with efficiency closing exactly: sum = v(full)-v(empty).
    A nonzero placebo attribution or a broken efficiency identity convicts the instrument."""
    import math
    from itertools import combinations

    def evaluate(terms, mask):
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
                total += w * (evaluate(terms, set(coalition) | {target}) - evaluate(terms, set(coalition)))
        return total

    axes = ["x", "y", "z"]
    terms = [([], [2]), (["x"], [1]), (["y"], [3]), (["x", "y"], [5])]
    assert shapley(terms, axes, "z") == 0
    assert shapley(terms, axes, "x") == Fraction(7, 2)
    assert shapley(terms, axes, "y") == Fraction(11, 2)
    total = sum(shapley(terms, axes, a) for a in axes)
    assert total == evaluate(terms, axes) - evaluate(terms, []) == 9

