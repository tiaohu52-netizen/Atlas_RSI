"""Minimal measurement languages: exact subset-minimality with non-uniqueness content."""
from fractions import Fraction

from atlas_runtime.specimens.minimal_language import expressible_in, minimal_language
from atlas_runtime.specimens.continuous_language import boolean_ideal
from atlas_runtime.specimens.polynomial import Ideal, Ring

LIMITS = {"max_variables": 8, "max_operations": 1_000_000, "max_coefficient_bits": 4096,
          "max_constraints": 16, "max_groebner_basis": 32, "max_groebner_pairs": 512,
          "max_terms": 4096, "max_degree": 32}


def ring(*names):
    return Ring(tuple(names), dict(LIMITS))


def mono(index, exp, n):
    return tuple(exp if j == index else 0 for j in range(n))


def circle_ideal(r):
    x2 = mono(0, 2, 2)
    y2 = mono(1, 2, 2)
    one = (0, 0)
    return Ideal(r, [{x2: Fraction(1), y2: Fraction(1), one: Fraction(-1)}])


def test_circle_x2_admits_either_variable_nonunique():
    """The mathematical showcase: x² on the circle rewrites as 1−y², so BOTH {x} and {y}
    alone suffice — minimal languages need not be unique, and the non-uniqueness is content."""
    r = ring("x", "y")
    ideal = circle_ideal(r)
    q = {mono(0, 2, 2): Fraction(1)}
    result = minimal_language(r, ideal, q)
    assert result["minimal_size"] == 1
    assert result["unique"] is False
    subsets = sorted(tuple(s["variables"]) for s in result["minimal_subsets"])
    assert subsets == [(0,), (1,)]


def test_circle_xy_needs_both():
    r = ring("x", "y")
    ideal = circle_ideal(r)
    q = {(1, 1): Fraction(1)}
    result = minimal_language(r, ideal, q)
    assert result["minimal_size"] == 2
    assert result["unique"] is True


def test_constant_question_empty_language():
    """x²+y² IS the constraint — modulo the ideal it is the constant 1, needing NO
    measurements at all. The empty language is the exact answer."""
    r = ring("x", "y")
    ideal = circle_ideal(r)
    q = {mono(0, 2, 2): Fraction(1), mono(1, 2, 2): Fraction(1)}
    result = minimal_language(r, ideal, q)
    assert result["minimal_size"] == 0


def test_expressible_certificate_is_valid_rewriting():
    """Certificate verification: q − rewriting must reduce to zero modulo the ideal."""
    r = ring("x", "y")
    ideal = circle_ideal(r)
    q = {mono(0, 2, 2): Fraction(1)}
    ok, cert = expressible_in(r, ideal, q, {1})
    assert ok
    rewriting = cert["rewriting"]
    # q − rewriting in the ideal means their difference's normal form is zero
    diff = dict(q)
    for monomial, coefficient in rewriting.items():
        diff[monomial] = diff.get(monomial, Fraction(0)) - coefficient
        if not diff[monomial]:
            del diff[monomial]
    assert ideal.normal(diff) == {}


def test_nonexpressible_obstruction_witness():
    r = ring("x", "y")
    ideal = circle_ideal(r)
    q = {(1, 1): Fraction(1)}  # xy — not expressible in x alone
    ok, cert = expressible_in(r, ideal, q, {0})
    assert not ok
    assert "obstruction_monomials" in cert


def test_boolean_consistency():
    """Consistency with the finite-cube semantics: x² on the boolean ideal reduces to x —
    minimal language {x}, matching the multilinear reduction exactly."""
    r = ring("x", "y")
    ideal = boolean_ideal(r)
    q = {mono(0, 2, 2): Fraction(1)}
    result = minimal_language(r, ideal, q)
    assert result["minimal_size"] == 1
    assert result["minimal_subsets"][0]["variables"] == [0]
    assert result["unique"] is True


def test_expressible_in_and_minimal_language_honor_limit_overrides():
    """Explicit budget parameters override ring.limits rather than being ignored."""
    tight = Ring(("x", "y"), {**LIMITS, "max_degree": 4})
    ideal = circle_ideal(tight)
    q = {mono(0, 6, 2): Fraction(1)}
    ok, _ = expressible_in(tight, ideal, q, {1}, max_degree=12, max_terms=4096)
    assert ok
    result = minimal_language(tight, ideal, q, extra_limits={"max_degree": 12}, max_subset_size=1)
    assert result["minimal_size"] == 1
