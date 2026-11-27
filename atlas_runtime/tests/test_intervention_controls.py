"""Intervention-control logic: exact confounding demonstration and proper-control validation."""
from fractions import Fraction

from atlas_runtime.specimens.intervention_controls import (
    InterventionSpecimen, cross_checkpoint_naive, decompose_cross_checkpoint, within_object_effect)

XS = [Fraction(1), Fraction(2), Fraction(3)]


def test_within_object_attributes_exactly():
    """Pre/post on same object: effect is exactly (k-1)·a·x — nothing else can leak in."""
    diffs = within_object_effect(lambda: InterventionSpecimen(a=2, b=5), k=3, xs=XS)
    assert diffs == [Fraction(4), Fraction(8), Fraction(12)]  # (3-1)·2·x


def test_cross_checkpoint_confounds_initialization():
    """The confound demonstrated exactly: two checkpoints where the ONLY intervention
    difference is absent — pure initialization difference — still show nonzero naive
    'effect'."""
    # same mechanism parameters a=2, but different initialization residue in b
    naive = cross_checkpoint_naive(
        lambda: InterventionSpecimen(a=2, b=5),
        lambda: InterventionSpecimen(a=2, b=7),  # init differs, no intervention at all
        XS)
    assert all(d == Fraction(-2) for d in naive)  # nonzero 'effect' with zero intervention


def test_exact_decomposition_on_transparent_specimen():
    result = decompose_cross_checkpoint(
        lambda: InterventionSpecimen(a=2, b=5),
        lambda: InterventionSpecimen(a=6, b=7),  # intervention scaled a by 3 AND init differs
        XS)
    assert result["decomposition_exact"] is True
    # intervention component: (6-2)·x; init component: +2 constant
    assert result["intervention_component"] == [Fraction(4), Fraction(8), Fraction(12)]
    assert result["initialization_component"] == [Fraction(2)] * 3
    # total = sum exactly
    assert result["total_observed_difference"] == [Fraction(6), Fraction(10), Fraction(14)]


def test_identifiability_boundary_statement():
    """The specimen's honesty: decomposition is possible here ONLY because construction
    is transparent. In nature, cross-checkpoint differences are unidentifiable without
    the within-object control — the specimen quantifies what the naive method miscounts."""
    result = decompose_cross_checkpoint(
        lambda: InterventionSpecimen(a=2, b=5),
        lambda: InterventionSpecimen(a=6, b=7), XS)
    naive_total = result["total_observed_difference"][0]
    true_intervention = result["intervention_component"][0]
    assert naive_total != true_intervention  # naive overcounts by exactly the init component
    assert naive_total - true_intervention == result["initialization_component"][0]
