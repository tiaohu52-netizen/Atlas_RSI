"""Contract tests for specimen provenance — including the negative controls."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from atlas_runtime.specimens.provenance import attach, revision_path, validate

BASE = {"format": "atlas-multilinear-specimen-v1", "axes": ["x"],
        "terms": [{"axes": [], "coefficient": [2]}], "readout": {"leaves": []}, "reference": {"active": []}}


def test_pure_specimen_valid_without_provenance():
    assert validate(BASE)["role"].startswith("pure specimen")


def test_stamped_provenance_validates():
    stamped = attach(BASE, "graded-9b", "rev-2026-11-25", "corner-enumeration@width-1")
    verdict = validate(stamped)
    assert verdict["status"] == "valid"
    assert verdict["source_id"] == "graded-9b"
    assert verdict["equivalence_asserted"] is False


def test_equivalence_claim_without_provenance_is_refused():
    forged = dict(BASE)
    forged["equivalent_to"] = "some-model"
    with pytest.raises(ValueError):
        validate(forged)


def test_partial_provenance_is_refused():
    with pytest.raises(ValueError):
        attach(BASE, "graded-9b", "", "corner-enumeration")
    bad = dict(BASE)
    bad["provenance"] = {"format": "atlas-specimen-provenance-v1", "source_id": "x"}
    with pytest.raises(ValueError):
        validate(bad)


def test_equivalence_language_marks_assertion():
    stamped = attach(BASE, "graded-9b", "rev1", "corner-enumeration",
                     equivalence_language=["corner-values@width-1"])
    assert validate(stamped)["equivalence_asserted"] is True


def test_revision_invariant_transforms_carry_over_others_must_refit():
    invariant = attach(BASE, "m", "r1", "revision-invariant:exact-capture")
    assert revision_path(invariant, "r2")["action"] == "carry-over"
    fitted = attach(BASE, "m", "r1", "corner-enumeration@width-1")
    verdict = revision_path(fitted, "r2")
    assert verdict["action"] == "refit-required"
    assert "never silently kept" in verdict["semantics"]
