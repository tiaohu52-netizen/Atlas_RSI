"""Tests for the revision executor — exactness of carry-over plus refusal negative controls."""

import sys
from fractions import Fraction
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from atlas_runtime.specimens.bridge import to_parametric, to_multilinear
from atlas_runtime.specimens.provenance import attach
from atlas_runtime.specimens.revision import execute_revision

BASE = {"format": "atlas-multilinear-specimen-v1", "axes": ["x", "y"],
        "terms": [{"axes": a, "coefficient": c} for a, c in
                  [([], [2]), (["x"], [1]), (["y"], [3]), (["x", "y"], [5])]],
        "readout": {"leaves": []}, "reference": {"active": []}}


def stamped_invariant():
    declaration = to_parametric(BASE)
    return attach(declaration, "graded", "rev1", "revision-invariant:parametric-bridge")


def test_carryover_substitution_is_exact():
    declaration = stamped_invariant()
    new_values = {name: str(v) for name, v in zip(declaration["parameters"], [10, 20, 30, 40])}
    result = execute_revision(declaration, "rev2", new_values)
    assert result["status"] == "carried-over"
    # materialize with the carried values and check corners against direct exact evaluation
    materialized = to_multilinear(declaration, {k: Fraction(v) for k, v in new_values.items()})
    # direct: c0 + c1*x + c2*y + c3*xy with the new coefficients
    # corner c bit i = axes[i]; c0 + c1*x + c2*y + c3*xy with the revised coefficients
    expect = [Fraction(10), Fraction(30), Fraction(40), Fraction(100)]
    from atlas_runtime.specimens.bridge import corner_table
    table = corner_table(materialized)
    for corner, value in enumerate(table):
        assert value[0] == expect[corner], (corner, value)
    # provenance chain records both revisions
    assert result["declaration"]["provenance"]["carried_from"] == "rev1"
    assert result["declaration"]["provenance"]["source_revision"] == "rev2"


def test_refit_required_is_refused_not_approximated():
    fitted = attach(to_parametric(BASE), "graded", "rev1", "corner-enumeration@width-1")
    result = execute_revision(fitted, "rev2", {})
    assert result["status"] == "refused"
    assert result["reason"] == "refit-required"


def test_partial_parameter_supply_is_refused():
    declaration = stamped_invariant()
    partial = {declaration["parameters"][0]: "7"}  # only one of four
    with pytest.raises(ValueError):
        execute_revision(declaration, "rev2", partial)
