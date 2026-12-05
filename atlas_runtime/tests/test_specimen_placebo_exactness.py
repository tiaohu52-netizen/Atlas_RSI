"""A placebo axis is compared the way its kind says it is (B2 gap two).

V1/V2 (structural_zero / weight_zero) are exact-null axes: they carry no tolerance
and are compared against an exact rational zero, in the same mouth as the F3
calibration standard. V3 (resolution_bounded) is the honest label for a float
reading: each V3 axis declares one registered numeric criterion -- either a finite
positive tolerance together with the source of that tolerance, or a bit-exact
comparison that names the estimator whose null readout is compared element-wise
against the reference readout.

The verdict is three-valued: clean, dirty (a proven false positive) and
unverified (the reading cannot settle the question). An unverified reading is
never a conviction and never a pass.
"""

from __future__ import annotations

import math
import re
import sys
from fractions import Fraction
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas_runtime.specimens.papers.pipelines import TRIPLET_DISPATCH
from atlas_runtime.specimens.papers.registry import claim_specs
from atlas_runtime.specimen_obligations import run as obligation_run
from atlas_runtime.specimens.papers.spec import score_claim_triplet

EXACT_AXES = {"G4.4"}

#: Every registered V3 comparison mode carries the payload that makes the
#: criterion checkable: resolution_bounded needs a positive finite tolerance and
#: the source of that tolerance; bit_exact_null_readout needs the estimator whose
#: null readout is compared element-wise against the reference readout.
PLACEBO_CRITERIA = {
    "resolution_bounded": ("tolerance", "tolerance_source"),
    "bit_exact_null_readout": ("expected_estimator", "reference"),
}


def _declares_numeric_criterion(verdict: dict) -> bool:
    """A V3 axis passes the guard when its comparison mode and payload are registered."""
    comparison = verdict.get("comparison")
    if comparison == "resolution_bounded":
        tolerance = verdict.get("tolerance")
        if tolerance is None:
            return False
        try:
            magnitude = float(tolerance)
        except (TypeError, ValueError):
            return False
        return (math.isfinite(magnitude) and magnitude > 0.0
                and bool(str(verdict.get("tolerance_source") or "").strip()))
    if comparison == "bit_exact_null_readout":
        return all(str(verdict.get(field) or "").strip()
                   for field in PLACEBO_CRITERIA[comparison])
    return False


def _score(**overrides):
    base = dict(
        paper_id="probe",
        claim="probe",
        pos_ok=True,
        pos_error=0.0,
        pos_tolerance=1.0,
        neg_status="rejected",
        placebo_kind="V1",
        placebo_effect=Fraction(0),
        reuse_ok=True,
        precision_level="P0",
    )
    base.update(overrides)
    return score_claim_triplet(**base)


def test_exact_null_axes_may_not_declare_a_tolerance():
    for kind in ("V1", "V2"):
        with pytest.raises(ValueError, match="must not declare a tolerance"):
            _score(placebo_kind=kind, placebo_tolerance=1e-9)


def test_a_float_reading_cannot_establish_an_exact_zero():
    report = _score(placebo_kind="V1", placebo_effect=0.0)
    verdict = report["scores"]["false_positive"]
    assert verdict["verdict"] == "unverified"
    assert verdict["comparison"] == "exact_rational"
    assert verdict["count"] == 0
    assert report["qualified"] is False
    assert "placebo" not in report["scores"]["rejection"]["accepted_when_expected_reject"]


def test_an_exact_rational_zero_is_clean_and_a_nonzero_exact_reading_is_convicted():
    clean = _score(placebo_kind="V1", placebo_effect=Fraction(0))
    assert clean["scores"]["false_positive"]["verdict"] == "clean"
    assert clean["qualified"] is True

    dirty = _score(placebo_kind="V1", placebo_effect=Fraction(1, 10))
    assert dirty["scores"]["false_positive"]["verdict"] == "dirty"
    assert dirty["scores"]["false_positive"]["count"] == 1
    assert dirty["qualified"] is False
    assert "placebo" in dirty["scores"]["rejection"]["accepted_when_expected_reject"]


def test_resolution_bounded_axes_need_a_tolerance_and_its_source():
    with pytest.raises(ValueError, match="positive finite placebo_tolerance"):
        _score(placebo_kind="V3", placebo_effect=0.0)
    with pytest.raises(ValueError, match="source of its tolerance"):
        _score(placebo_kind="V3", placebo_effect=0.0, placebo_tolerance=1e-12)


def test_a_broken_placebo_axis_is_still_convicted():
    report = _score(
        placebo_kind="V3",
        placebo_effect=0.5,
        placebo_tolerance=1e-12,
        placebo_tolerance_source="probe",
    )
    verdict = report["scores"]["false_positive"]
    assert verdict["verdict"] == "dirty"
    assert verdict["count"] == 1
    assert report["qualified"] is False
    assert "placebo" in report["scores"]["rejection"]["accepted_when_expected_reject"]


def test_every_paper_axis_matches_the_kind_the_registry_declares():
    declared = {spec["claim_id"]: spec["placebo_kind"] for spec in claim_specs()}
    for claim_id in sorted(TRIPLET_DISPATCH):
        report = TRIPLET_DISPATCH[claim_id]()["scores"]
        verdict = report["scores"]["false_positive"]
        assert verdict["placebo_kind"] == declared[claim_id], claim_id
        assert verdict["verdict"] == "clean", claim_id
        assert verdict["count"] == 0, claim_id
        if verdict["placebo_kind"] == "V3":
            assert verdict["comparison"] in PLACEBO_CRITERIA, claim_id
            assert _declares_numeric_criterion(verdict), claim_id
        else:
            assert verdict["tolerance"] is None, claim_id
            assert verdict["comparison"] == "exact_rational", claim_id


def test_the_exact_axis_reads_an_integer_count_and_declares_no_tolerance():
    report = TRIPLET_DISPATCH["G4.4"]()["scores"]
    verdict = report["scores"]["false_positive"]
    assert verdict["placebo_kind"] == "V1"
    assert verdict["comparison"] == "exact_rational"
    assert verdict["tolerance"] is None
    assert isinstance(verdict["observed_effect"], int)
    assert obligation_run("g4_4_exact_zero_count")["status"] == "locally_closed"


def test_the_axes_whose_reading_is_not_exactly_zero_are_declared_resolution_bounded():
    g41 = TRIPLET_DISPATCH["G4.1"]()["scores"]["scores"]["false_positive"]
    assert g41["placebo_kind"] == "V3"
    g65 = TRIPLET_DISPATCH["G6.5"]()["scores"]["scores"]["false_positive"]
    assert g65["placebo_kind"] == "V3"
    assert obligation_run("g4_1_resolution_bounded")["status"] == "locally_closed"
    assert obligation_run("g6_5_resolution_bounded")["status"] == "locally_closed"


def test_no_paper_axis_declares_a_v1_or_v2_kind_together_with_a_tolerance():
    package = Path(__file__).resolve().parent.parent / "specimens" / "papers"
    pattern = re.compile(r'placebo_kind="(V1|V2)"')
    offenders = []
    for path in sorted(package.glob("*.py")):
        lines = path.read_text(encoding="utf-8").splitlines()
        for index, line in enumerate(lines):
            if pattern.search(line):
                window = "\n".join(lines[index:index + 6])
                if "placebo_tolerance=" in window:
                    offenders.append("%s:%d" % (path.name, index + 1))
    assert offenders == []



def test_a_v3_axis_without_a_registered_numeric_criterion_is_rejected():
    accepted = {
        "placebo_kind": "V3",
        "comparison": "resolution_bounded",
        "tolerance": 1e-12,
        "tolerance_source": "probe",
    }
    assert _declares_numeric_criterion(accepted) is True, accepted
    accepted_exact = {
        "placebo_kind": "V3",
        "comparison": "bit_exact_null_readout",
        "expected_estimator": "ols",
        "reference": "null_design_readout",
    }
    assert _declares_numeric_criterion(accepted_exact) is True, accepted_exact
    rejected = [
        {"placebo_kind": "V3", "comparison": "resolution_bounded",
         "tolerance": None, "tolerance_source": "probe"},
        {"placebo_kind": "V3", "comparison": "resolution_bounded",
         "tolerance": 0.0, "tolerance_source": "probe"},
        {"placebo_kind": "V3", "comparison": "resolution_bounded",
         "tolerance": float("nan"), "tolerance_source": "probe"},
        {"placebo_kind": "V3", "comparison": "resolution_bounded",
         "tolerance": 1e-9, "tolerance_source": "   "},
        {"placebo_kind": "V3", "comparison": "bit_exact_null_readout"},
        {"placebo_kind": "V3", "comparison": "bit_exact_null_readout",
         "expected_estimator": "ols"},
        {"placebo_kind": "V3", "comparison": "approximately_equal",
         "tolerance": 1.0, "tolerance_source": "probe"},
        {},
    ]
    for verdict in rejected:
        assert _declares_numeric_criterion(verdict) is False, verdict
