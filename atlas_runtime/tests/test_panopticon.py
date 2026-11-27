"""Unit tests for the panopticon dossier and verification harness pure logic."""

import json
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from examples.study_panopticon import corner_specimen, delta_operator, mobius, shapley_sobol


def test_mobius_inverts_subset_sum_exactly():
    values = {mask: tuple(Fraction(mask + j, 7) for j in range(3)) for mask in range(16)}
    coefficients = mobius(values)
    for mask in range(16):
        recomposed = [Fraction(0)] * 3
        for term, row in coefficients.items():
            if term & mask == term:
                recomposed = [a + b for a, b in zip(recomposed, row)]
        assert tuple(recomposed) == values[mask]


def test_mobius_zero_along_invariant_axis():
    base = {mask: (Fraction(mask % 5),) for mask in range(8)}
    values = {mask: base[mask & 0b0111] for mask in range(16)}
    coefficients = mobius(values)
    for term, row in coefficients.items():
        if term & 0b1000:
            assert all(c == 0 for c in row)


def test_shapley_sums_to_total_effect():
    values = {mask: tuple(Fraction((mask * (j + 3)) % 11 - 5, 3) for j in range(2)) for mask in range(16)}
    shapley, sobol = shapley_sobol(values, 2)
    for j in range(2):
        total = sum(shapley[i][j] for i in range(4))
        assert total == values[0b1111][j] - values[0][j]


def test_delta_operator_shape():
    name, operators = delta_operator("knobs[3]")
    assert name == "delta_knobs3"
    expressions = operators[name]
    assert len(expressions) == 16
    node = expressions[0]
    assert set(node) == {"sub"}
    first, second = node["sub"]
    assert first == {"probe": {"mask": [], "output": 0}}
    assert second == {"probe": {"mask": ["knobs[3]"], "output": 0}}


def _mini_dossier():
    corners = []
    for mask in range(256):
        value = Fraction(mask % 13, 10)
        corners.append(dict(mask=mask, mpf=[str(value + Fraction(j, 100)) for j in range(16)],
                            torch64=[float(value)] * 16, float64_error=0.0))
    return {"measurement_language": {"axes": ["input_ids[%d]" % i for i in range(4)] + ["knobs[%d]" % i for i in range(4)]},
            "subjects": {"graded.artifact": {"corners": corners}}}


def test_corner_specimen_is_exact_rational_multilinear():
    specimen = corner_specimen(_mini_dossier(), "graded.artifact")
    assert specimen["format"] == "atlas-multilinear-specimen-v1"
    assert len(specimen["terms"]) == 256
    seen = {tuple(sorted(term["axes"])) for term in specimen["terms"]}
    assert len(seen) == 256
    for term in specimen["terms"]:
        assert len(term["coefficient"]) == 16
        for entry in term["coefficient"]:
            Fraction(entry)  # every coefficient parses as an exact rational


def test_corner_specimen_replays_table():
    dossier = _mini_dossier()
    specimen = corner_specimen(dossier, "graded.artifact")
    axes = specimen["axes"]
    coefficients = {}
    for term in specimen["terms"]:
        mask = sum(1 << axes.index(a) for a in term["axes"])
        coefficients[mask] = tuple(Fraction(c) for c in term["coefficient"])
    for row in dossier["subjects"]["graded.artifact"]["corners"][:8]:
        mask = row["mask"]
        recomposed = [Fraction(0)] * 16
        for term, vector in coefficients.items():
            if term & mask == term:
                recomposed = [a + b for a, b in zip(recomposed, vector)]
        truth = tuple(Fraction(v) for v in row["mpf"])
        assert tuple(recomposed) == truth
