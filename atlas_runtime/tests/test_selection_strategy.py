"""Ablation arms for the corner-selection rule: disagree (default), shuffle, sequential."""

import pytest

from atlas_runtime.specimens.active import Surface, research

AXES = ("a", "b", "c", "d")
SUPPORT = {"a", "c", "d"}


def observation(active):
    active = set(active)
    return (2.0 + 4.0 * ("b" in active) - 7.0 * (SUPPORT <= active),)


def surface():
    return Surface(AXES, observation, {})


def measured_masks(report):
    masks = {}
    for row in report["trials"]:
        if "observed" in row:
            masks[sum(1 << AXES.index(a) for a in row["changed"])] = row
    return masks


def test_default_strategy_matches_explicit_disagree():
    default = research(surface(), 18, seed=7)
    explicit = research(surface(), 18, seed=7, strategy="disagree")
    assert default["trials"] == explicit["trials"]


def test_shuffle_arm_is_deterministic_per_seed():
    first = research(surface(), 18, seed=7, strategy="shuffle")
    second = research(surface(), 18, seed=7, strategy="shuffle")
    assert [r["changed"] for r in first["trials"]] == [r["changed"] for r in second["trials"]]
    reasons = {r["reason"] for r in first["trials"]}
    assert reasons <= {"reference", "repeat_reference", "return_to_reference", "shuffle"}
    assert "shuffle" in reasons


def test_sequential_arm_scans_in_ascending_mask_order():
    report = research(surface(), 18, seed=7, strategy="sequential")
    selected = [sum(1 << AXES.index(a) for a in r["changed"])
                for r in report["trials"] if r["reason"] == "sequential"]
    assert selected == sorted(selected) and len(selected) > 2


def test_strategy_arms_still_fit_and_audit():
    for strategy in ("disagree", "shuffle", "sequential"):
        report = research(surface(), 18, seed=7, strategy=strategy)
        assert report["reference_reproduced"], strategy
        assert report["specimen"]["format"] == "atlas-multilinear-specimen-v1"
        if "audit" in report:
            assert report["audit"]["trials"], strategy


def test_unknown_strategy_rejected():
    with pytest.raises(ValueError):
        research(surface(), 18, seed=7, strategy="bogus")


def test_support_subcube_completion_is_measurable():
    report = research(surface(), 18, seed=7, strategy="disagree")
    masks = measured_masks(report)
    support_mask = sum(1 << AXES.index(a) for a in SUPPORT)
    complete = {m for m in masks if m & support_mask == m}
    assert len(complete) == (1 << support_mask.bit_count())
