"""Tests for the unified operator contract — routing, envelope, cross-engine consistency."""

import sys
from fractions import Fraction
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from atlas_runtime.specimens.operator_contract import route, study_unified, wrap, UNIFIED_FORMAT
from atlas_runtime.specimens.bridge import to_parametric, measured_values


def multilinear(terms):
    return {"format": "atlas-multilinear-specimen-v1", "axes": ["x", "y"],
            "terms": [{"axes": a, "coefficient": c} for a, c in terms],
            "readout": {"leaves": []}, "reference": {"active": []}}


BASE = multilinear([([], [2]), (["x"], [1]), (["y"], [3]), (["x", "y"], [5])])


def test_route_picks_correct_engine_and_refuses_unknown():
    assert route("atlas-multilinear-specimen-v1") == "multilinear"
    assert route("atlas-parametric-polynomial-specimen-v1") == "parametric-polynomial"
    with pytest.raises(ValueError):
        route("atlas-nonexistent-v1")


def test_envelope_carries_level_and_preserves_engine_report():
    report = {"status": "transportable", "semantics": "test", "custom": {"nested": 1}}
    cert = wrap("multilinear", report, BASE, BASE)
    assert cert["format"] == UNIFIED_FORMAT
    assert cert["evidence"]["level"] == "P0"
    assert cert["evidence"]["provenance"]["source_format"] == "atlas-multilinear-specimen-v1"
    assert cert["engine_report"] is report  # verbatim — presentation normalized, evidence never rewritten
    with pytest.raises(ValueError):
        wrap("multilinear", {"no_status": True})


def test_unified_dispatch_multilinear_end_to_end():
    operators = {"mix": [{"add": [{"probe": {"mask": [], "output": 0}},
                                  {"probe": {"mask": ["x"], "output": 0}}]}]}
    cert = study_unified(BASE, BASE, [[], ["x"]], operators, ["mix"])
    assert cert["format"] == UNIFIED_FORMAT
    assert cert["engine"] == "multilinear"
    assert cert["status"] == "transportable"
    assert cert["engine_report"]["result"]["equal"] is True


def test_cross_engine_consistency_on_bridged_specimen():
    """The deep contract property: a multilinear specimen and its exact parametric bridge are
    the same mathematical object in two formats — the unified contract must route both and
    produce consistent verdict families for the identity operator."""
    declaration = to_parametric(BASE)
    values = measured_values(BASE)
    cert_ml = study_unified(
        BASE, BASE, [[], ["x"]],
        {"id": [{"probe": {"mask": [], "output": 0}}]}, ["id"])
    points = []
    for corner in range(4):
        point = {axis: str((corner >> index) & 1) for index, axis in enumerate(("x", "y"))}
        point.update({name: str(v) for name, v in values.items()})
        points.append(point)
    cert_pp = study_unified(
        declaration, declaration, {"constraints": [], "points": points},
        {"id": [{"probe": 0}]}, ["id"],
        max_operations=10_000_000)
    assert cert_ml["engine"] == "multilinear"
    assert cert_pp["engine"] == "parametric-polynomial"
    assert cert_ml["status"] == cert_pp["status"] == "transportable"
    # same object, two formats, one contract: evidence level must agree exactly
    assert cert_ml["evidence"]["level"] == cert_pp["evidence"]["level"] == "P0"
