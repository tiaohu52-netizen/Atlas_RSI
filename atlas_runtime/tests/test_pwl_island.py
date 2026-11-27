"""Second island validation: exact bounded equivalence, witnesses, region divergence."""
from fractions import Fraction

from atlas_runtime.specimens.pwl_island import PiecewiseLinearSystem, bounded_equivalence, region_divergence

IDENTITY = [[Fraction(1)]]


def sys_linear(scale):
    """Pure linear scalar system — piecewise system whose branches coincide."""
    return PiecewiseLinearSystem(
        dim=1, guard=[Fraction(1)], threshold=Fraction(0),
        branches=[[[scale]], [[scale]]],  # both branches identical — effectively linear
        readout=[Fraction(1)], initial=[Fraction(0)])


def test_equivalent_systems_confirmed_with_honest_horizon():
    result = bounded_equivalence(sys_linear(Fraction(2)), sys_linear(Fraction(2)),
                                 alphabet=[Fraction(0), Fraction(1)], horizon=4)
    assert result["equivalent"] is True
    assert result["horizon"] == 4
    assert "undecidable" in result["semantics"]  # honesty marker present


def test_different_systems_exact_witness():
    result = bounded_equivalence(sys_linear(Fraction(2)), sys_linear(Fraction(3)),
                                 alphabet=[Fraction(1)], horizon=4)
    assert result["equivalent"] is False
    # input 1: state after step = scale·1 — outputs 2 vs 3 diverge at position 0
    assert result["witness"]["position"] == 0
    assert result["witness"]["values"] == [Fraction(2), Fraction(3)]


def test_piecewise_branching_matters():
    """A genuinely piecewise system: guard x >= 0 — branches differ in sign."""
    sys_pwl = PiecewiseLinearSystem(
        dim=1, guard=[Fraction(1)], threshold=Fraction(0),
        branches=[[[Fraction(2)]], [[Fraction(-1)]]],  # positive: double; negative: negate
        readout=[Fraction(1)], initial=[Fraction(0)])
    lin = sys_linear(Fraction(2))
    # inputs positive-only: piecewise behaves exactly like the linear double — equivalent
    result = bounded_equivalence(sys_pwl, lin, alphabet=[Fraction(1)], horizon=3)
    assert result["equivalent"] is True
    # include negative input: divergence witness
    result2 = bounded_equivalence(sys_pwl, lin, alphabet=[Fraction(1), Fraction(-2)], horizon=3)
    assert result2["equivalent"] is False


def test_region_divergence_structural():
    """Systems output-equivalent on an alphabet but taking different branches — structural
    divergence detection beyond observational equivalence."""
    sys_a = PiecewiseLinearSystem(
        dim=1, guard=[Fraction(1)], threshold=Fraction(5),
        branches=[[[Fraction(1)]], [[Fraction(1)]]],  # same map either way — outputs identical
        readout=[Fraction(1)], initial=[Fraction(0)])
    sys_b = sys_linear(Fraction(1))
    # outputs always identical — observational equivalence
    assert bounded_equivalence(sys_a, sys_b, [Fraction(1)], 2)["equivalent"] is True
    # but regions can diverge: sys_a branches on threshold 5, sys_b never branches
    div = region_divergence(sys_a, sys_b, [Fraction(1), Fraction(6)], 2)
    assert div["diverge"] is True


def test_horizon_is_the_frontier():
    """The honesty test: certificate never claims unbounded equivalence."""
    result = bounded_equivalence(sys_linear(Fraction(1)), sys_linear(Fraction(1)),
                                 [Fraction(0)], horizon=2)
    assert "not claimed" in result["semantics"]
