"""Tests for the bridge between multilinear corner specimens and parametric polynomials."""

import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from atlas_runtime.specimens.bridge import to_parametric, measured_values, to_multilinear, corner_table, parameter_name
from atlas_runtime.specimens.polynomial_operators import study_polynomial
from atlas_runtime.specimens.oracle import study as oracle_study


def specimen(axes, terms):
    return {"format": "atlas-multilinear-specimen-v1", "axes": axes,
            "terms": [{"axes": sorted(a), "coefficient": c} for a, c in terms],
            "readout": {"leaves": []}, "reference": {"active": []}}


BASE = specimen(["x", "y"], [
    ([], [2]), (["x"], [1]), (["y"], [3]), (["x", "y"], [5]),
])


def corner_point(axes, values, corner):
    point = {axis: str((corner >> index) & 1) for index, axis in enumerate(axes)}
    point.update({name: str(value) for name, value in values.items()})
    return point


def test_parametric_bridge_round_trip_is_exact():
    declaration = to_parametric(BASE)
    assert declaration["format"] == "atlas-parametric-polynomial-specimen-v1"
    assert len(declaration["parameters"]) == 4  # four terms times one output
    values = measured_values(BASE)
    materialized = to_multilinear(declaration, values)
    assert corner_table(materialized) == corner_table(BASE)


def test_exact_symbolic_gradient_training_on_bridged_specimen():
    one_axis = specimen(["x"], [([], [1]), (["x"], [2])])
    declaration = to_parametric(one_axis)
    values = measured_values(one_axis)
    rate, weight, target = Fraction(1, 10), Fraction(2), Fraction(5)
    train = {"kind": "gradient_step", "learning_rate": str(rate),
             "samples": [{"inputs": {"x": "1"}, "targets": [str(target)], "weight": str(weight)}]}
    points = [corner_point(["x"], values, corner) for corner in (0, 1)]
    report = study_polynomial(declaration, declaration,
                              {"constraints": [], "points": points}, {"train": train}, ["train"],
                              max_operations=10_000_000)
    assert report["status"] == "transportable"
    # exact by hand: residual at x=1 is c0 + c1 - 5 = -2; each gradient is 2*w*factor*residual.
    c0, c1 = Fraction(1), Fraction(2)
    residual = c0 + c1 - target
    c0_new = c0 - rate * 2 * weight * 1 * residual
    c1_new = c1 - rate * 2 * weight * 1 * residual
    rows = {tuple(sorted((k, v) for k, v in row["point"].items() if k == "x")): row["values"]
            for row in report["result"]["evaluations"]}
    at_zero = next(row["values"] for row in report["result"]["evaluations"] if row["point"]["x"] == "0")
    at_one = next(row["values"] for row in report["result"]["evaluations"] if row["point"]["x"] == "1")
    assert Fraction(at_zero[0]) == c0_new
    assert Fraction(at_one[0]) == c0_new + c1_new
    assert c0_new == Fraction(9, 5) and c1_new == Fraction(14, 5)


def test_trained_specimen_materializes_and_composes_with_oracle():
    declaration = to_parametric(BASE)
    values = measured_values(BASE)
    rate, target = Fraction(1, 2), Fraction(0)
    train = {"kind": "gradient_step", "learning_rate": str(rate),
             "samples": [{"inputs": {"x": "1", "y": "1"}, "targets": [str(target)]}]}
    points = [corner_point(["x", "y"], values, corner) for corner in range(4)]
    report = study_polynomial(declaration, declaration,
                              {"constraints": [], "points": points}, {"train": train}, ["train"],
                              max_operations=10_000_000)
    assert report["status"] == "transportable"
    # Materialize the trained fictional model from its exact corner evaluations — a multilinear
    # surface is determined by its corners, so this is exact, not a fit.
    trained_values = {}
    for row in report["result"]["evaluations"]:
        corner = sum((1 << i) for i, axis in enumerate(("x", "y")) if row["point"][axis] == "1")
        trained_values[corner] = Fraction(row["values"][0])
    # invert corner values to coefficients by mobius inversion, exact
    terms = []
    for bits in range(4):
        coefficient = Fraction(0)
        for sub in range(4):
            if sub & ~bits == 0:
                sign = Fraction((-1) ** (bin(bits).count("1") - bin(sub).count("1")))
                coefficient += sign * trained_values[sub]
        if coefficient:
            terms.append({"axes": sorted(a for i, a in enumerate(("x", "y")) if bits >> i & 1),
                          "coefficient": [str(coefficient)]})
    trained_specimen = specimen(["x", "y"], [(t["axes"], t["coefficient"]) for t in terms])
    assert corner_table(trained_specimen)[3][0] == trained_values[3]
    # the oracle answers questions on the post-training fictional model, still zero forwards
    delta = {"delta": [{"sub": [{"probe": {"mask": [], "output": 0}},
                                {"probe": {"mask": ["x"], "output": 0}}]}]}
    answer = oracle_study(trained_specimen, delta, ["delta"], targets=[{"mask": [], "outputs": [0]}])
    assert answer["status"] == "ready"
    assert answer["language_size"] == 2


def test_materialization_fails_closed_outside_multilinear_class():
    declaration = to_parametric(BASE)
    declaration["outputs"][0]["terms"][0]["powers"][0] = 2  # x^2 leaves the class
    values = measured_values(BASE)
    try:
        to_multilinear(declaration, values)
        raise AssertionError("should have raised")
    except ValueError as exc:
        assert "multilinear" in str(exc)


def test_training_certificate_is_exact_affine():
    spec = {"format": "atlas-multilinear-specimen-v1", "axes": ["x"],
            "terms": [{"axes": [], "coefficient": [1]}, {"axes": ["x"], "coefficient": [2]}],
            "readout": {"leaves": []}, "reference": {"active": []}}
    from atlas_runtime.specimens.bridge import training_certificate
    train = {"kind": "gradient_step", "learning_rate": "1/10",
             "samples": [{"inputs": {"x": "1"}, "targets": ["5"], "weight": "2"}]}
    cert = training_certificate(spec, train)
    assert cert["format"] == "atlas-specimen-training-certificate-v1"
    rows = {tuple(row["input_powers"]): row for row in cert["rows"]}
    # hand-computed: residual c0+c1-5 at x=1, gradient 4(c0+c1-5), rate 1/10
    assert rows[(0,)]["offset"] == "2" and rows[(0,)]["matrix_row"] == ["3/5", "-2/5"]
    assert rows[(1,)]["offset"] == "2" and rows[(1,)]["matrix_row"] == ["-2/5", "3/5"]
    # consistency: applying the affine map to the measured values reproduces exact trained values
    for powers, row in rows.items():
        values = [Fraction(1), Fraction(2)]
        updated = Fraction(row["offset"]) + sum(Fraction(entry) * v for entry, v in zip(row["matrix_row"], values))
        if powers == (0,):
            assert updated == Fraction(9, 5)
        else:
            assert updated == Fraction(14, 5)
