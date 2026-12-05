"""End-to-end tests for the unified operator worker entry."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from python.worker_op_specimen_operator import op_specimen_operator

BASE = {"format": "atlas-multilinear-specimen-v1", "axes": ["x", "y"],
        "terms": [{"axes": a, "coefficient": c} for a, c in
                  [([], [2]), (["x"], [1]), (["y"], [3]), (["x", "y"], [5])]],
        "readout": {"leaves": []}, "reference": {"active": []}}


def request(**overrides):
    req = {"source": BASE, "surrogate": BASE, "domain": [[], ["x"]],
           "operators": {"id": [{"probe": {"mask": [], "output": 0}}]}, "steps": ["id"]}
    req.update(overrides)
    return req


def test_multilinear_end_to_end_through_worker():
    out = op_specimen_operator(None, request())
    assert "done" in out[0]
    cert = out[0]["done"]["output"]["value"]
    assert cert["format"] == "atlas-operator-certificate-v1"
    assert cert["engine"] == "multilinear"
    assert cert["status"] == "transportable"
    assert out[0]["done"]["n_forward"] == 0


def test_parametric_end_to_end_through_worker():
    from atlas_runtime.specimens.bridge import to_parametric, measured_values
    declaration = to_parametric(BASE)
    values = measured_values(BASE)
    points = []
    for corner in range(4):
        point = {axis: str((corner >> index) & 1) for index, axis in enumerate(("x", "y"))}
        point.update({name: str(v) for name, v in values.items()})
        points.append(point)
    out = op_specimen_operator(None, request(
        source=declaration, surrogate=declaration,
        domain={"constraints": [], "points": points},
        operators={"id": [{"probe": 0}]}, steps=["id"],
        limits={"max_operations": 10_000_000}))
    assert "done" in out[0]
    cert = out[0]["done"]["output"]["value"]
    assert cert["engine"] == "parametric-polynomial"
    assert cert["status"] == "transportable"


def test_unknown_format_fails_closed_not_guessed():
    bad = dict(BASE)
    bad["format"] = "atlas-nonexistent-v1"
    out = op_specimen_operator(None, request(source=bad))
    assert "error" in out[0]
    assert out[0]["error"]["type"] == "OperatorContractRouting"


def test_unsupported_fields_and_missing_required_are_rejected():
    with pytest.raises(ValueError):
        op_specimen_operator(None, request(extra_field=1))
    incomplete = request()
    del incomplete["surrogate"]
    with pytest.raises(ValueError):
        op_specimen_operator(None, incomplete)
