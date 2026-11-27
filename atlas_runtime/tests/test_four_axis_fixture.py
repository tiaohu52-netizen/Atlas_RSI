from __future__ import annotations

import copy

from external.producers.four_axis_fixture import AXES, generate_four_axis_fixture, validate_four_axis_fixture


def test_four_axis_fixture_has_source_generated_pairs_and_heldout_checks():
    fixture = generate_four_axis_fixture(seed=7, training_steps=2, heldout_rows=3)
    assert set(fixture["axes"]) == set(AXES)
    assert fixture["completeness"] == {
        "paired_axis_count": 4,
        "required_axis_count": 4,
        "all_source_generated": True,
        "all_heldout": True,
        "all_comparable": True,
    }
    assert validate_four_axis_fixture(fixture) == []
    for axis in AXES:
        cell = fixture["axes"][axis]
        assert cell["paired"]["baseline"]["context_sha256"] == cell["paired"]["response"]["context_sha256"]
        assert cell["heldout"]["baseline"]["context_sha256"] == cell["heldout"]["response"]["context_sha256"]
        assert cell["source_generated_conditions"]["source_sha256"] == fixture["provenance"]["source"]["sha256"]


def test_four_axis_validator_rejects_caller_tampered_context():
    fixture = generate_four_axis_fixture(seed=8, training_steps=1, heldout_rows=2)
    broken = copy.deepcopy(fixture)
    broken["axes"]["training"]["heldout"]["response"]["context_sha256"] = "tampered"
    assert any("held-out" in error for error in validate_four_axis_fixture(broken))


def test_four_axis_validator_rejects_missing_axis():
    fixture = generate_four_axis_fixture(seed=9, training_steps=1, heldout_rows=2)
    del fixture["axes"]["internal_change"]
    assert validate_four_axis_fixture(fixture) == ["all four response axes are required"]
