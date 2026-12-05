"""Contract tests for mechanized precision-level enforcement. Every admission path needs
its negative control: a gate that never bites is not a gate."""

import sys
from fractions import Fraction
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from atlas_runtime.specimens.evidence_levels import (
    LevelConfusion, convict, propose, restate_undecided, tag,
)

PROV = {"instrument": "test", "inputs": "synthetic"}


def test_theorem_grade_evidence_admits_theorem_claims():
    evidence = tag("P1", {"interval": [0, 0]}, PROV)
    verdict = convict(evidence, "P1", "dead direction certified")
    assert verdict["status"] == "admitted"


def test_float_scan_cannot_convict_even_when_its_content_is_correct():
    """The core fail-closed rule: a P3 scan proposing the true plane location still cannot
    convict — correctness of content does not raise the level."""
    evidence = tag("P3", {"plane_at": 0.7186534527}, PROV)
    with pytest.raises(LevelConfusion):
        convict(evidence, "P1", "certify the plane location")


def test_statistics_never_convicts():
    evidence = tag("P4", {"frequency": 0.705, "samples": 400}, PROV)
    with pytest.raises(LevelConfusion):
        convict(evidence, "P0", "exact region volume")


def test_low_strata_may_always_propose():
    for level in ("P3", "P4", "P0"):
        verdict = propose(tag(level, {}, PROV), "scan proposes bracket for certification")
        assert verdict["status"] == "proposal"
        assert "not evidence" in verdict["semantics"]


def test_higher_theorem_grade_covers_lower_claim():
    """P2 structural facts are the strongest layer; they may support P1/P0-level claims."""
    evidence = tag("P2", {"support": ["k1"]}, PROV)
    assert convict(evidence, "P0", "margin independent of k0")["status"] == "admitted"


def test_untagged_evidence_is_refused():
    with pytest.raises(ValueError):
        convict({"level": "P1", "payload": {}}, "P1", "missing the format tag")


def test_missing_provenance_is_refused():
    with pytest.raises(ValueError):
        tag("P0", {}, "")


def test_failed_certification_restates_as_undecided_not_success():
    report = {"certified": False, "status": "depth_exhausted"}
    verdict = restate_undecided(report)
    assert verdict["status"] == "undecided"
    # the confusion case: failure rewritten as success must be rejected
    forged = {"certified": False, "status": "certified"}
    with pytest.raises(LevelConfusion):
        restate_undecided(forged)


def test_exact_rational_zero_is_the_strongest_finite_evidence():
    evidence = tag("P0", {"attribution": Fraction(0)}, PROV)
    verdict = convict(evidence, "P0", "placebo attribution exactly zero")
    assert verdict["status"] == "admitted"
