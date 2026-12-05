"""Tests for exact higher-order interaction attribution — on synthetic surfaces whose
ground truth is known by construction, including negative controls."""

import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from atlas_runtime.specimens.interactions import attribute_interaction


class SyntheticSurface:
    """Multilinear ground truth: exact evaluation, no noise — the instrument faces perfect data."""

    def __init__(self, axes, terms):
        self.axes = tuple(axes)
        self.terms = terms  # list of (axes_tuple, coefficient)

    def observe(self, names):
        active = set(names)
        total = Fraction(0)
        for axes, coefficient in self.terms:
            if axes and all(a in active for a in axes):
                total += Fraction(coefficient)
        return (total,)


def run(surface, group):
    base = surface.observe(())
    return attribute_interaction(surface, group, base, 0, surface.observe)


def test_pure_threeway_interaction_is_attributed_exactly():
    surface = SyntheticSurface(["x", "y", "z", "w"], [(("x", "y", "z"), 7)])
    participants, report = run(surface, ["x", "y", "z", "w"])
    assert report["status"] == "attributed"
    assert set(participants) == {"x", "y", "z"}
    assert report["order"] == 3


def test_pairwise_interaction_still_attributed():
    surface = SyntheticSurface(["a", "b", "c"], [(("a", "b"), 4)])
    participants, report = run(surface, ["a", "b", "c"])
    assert report["status"] == "attributed"
    assert set(participants) == {"a", "b"}
    assert report["order"] == 2


def test_independent_effects_are_not_convicted_as_interaction():
    """Negative control: independent single-axis effects must NOT be reported as an interaction."""
    surface = SyntheticSurface(["x", "y"], [(("x",), 2), (("y",), 3)])
    participants, report = run(surface, ["x", "y"])
    assert participants is None
    assert report["status"] in ("not_an_interaction", "verification_failed")


def test_flat_group_reports_nothing_to_attribute():
    surface = SyntheticSurface(["x", "y"], [(("x",), 2)])
    participants, report = run(surface, ["y"])
    assert participants is None
    assert report["status"] == "group_does_not_fire"


def test_mixed_orders_fail_closed():
    """A surface with both an independent effect and an interaction in the same group is not
    a pure interaction — the instrument must refuse rather than guess."""
    surface = SyntheticSurface(["x", "y", "z"], [(("x",), 2), (("y", "z"), 5)])
    participants, report = run(surface, ["x", "y", "z"])
    assert participants is None
    # fail-closed either way: elimination cannot isolate a pure participant set when an
    # independent effect keeps every probe firing — the verdict must never be a guess
    assert report["status"] in ("not_an_interaction", "verification_failed")
