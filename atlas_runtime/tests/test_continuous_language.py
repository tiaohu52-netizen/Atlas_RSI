"""Continuous measurement language: quotient-ring degree semantics."""
from fractions import Fraction

from atlas_runtime.specimens.continuous_language import (
    boolean_ideal, measurement_language, quotient_support,
)
from atlas_runtime.specimens.polynomial import Ideal, Ring

LIMITS = {"max_variables": 8, "max_operations": 1_000_000, "max_coefficient_bits": 4096,
          "max_constraints": 16, "max_groebner_basis": 32, "max_groebner_pairs": 512,
          "max_terms": 4096, "max_degree": 32}


def ring(*names):
    return Ring(tuple(names), dict(LIMITS))


def mono(index, exp, n):
    return tuple(exp if j == index else 0 for j in range(n))


def test_boolean_reduction_is_multilinear_reduction():
    """Consistency theorem: modulo the boolean ideal, normal forms are exactly the fully
    reduced multilinear forms — the finite-case minimal language is the special case."""
    r = ring("x", "y", "z")
    ideal = boolean_ideal(r)
    # x^2 y + x z + y^3 -> xy + xz + y  (x^2=x, y^3=y)
    poly = {(2, 1, 0): Fraction(1), (1, 0, 1): Fraction(1), (0, 3, 0): Fraction(1)}
    nf = ideal.normal(poly)
    assert nf == {(1, 1, 0): Fraction(1), (1, 0, 1): Fraction(1), (0, 1, 0): Fraction(1)}
    support = quotient_support(ideal, poly)
    assert support["variables"] == [0, 1, 2]
    assert support["degrees"] == {"0": 1, "1": 1, "2": 1}  # all multilinear: degree exactly 1


def test_constraint_eliminates_variable_from_language():
    """The quotient-ring semantics' genuinely continuous content: x^2 + y^2 = 1 means x^2 + y
    reduces to 1 - y^2 + y — x is NOT in the measurement language even though the question
    names it syntactically. The constraint quotient removes measurable dimensions."""
    r = ring("x", "y")
    ideal = Ideal(r, [{(2, 0): Fraction(1), (0, 2): Fraction(1), (0, 0): Fraction(-1)}])
    support = quotient_support(ideal, {(2, 0): Fraction(1), (0, 1): Fraction(1)})
    assert support["variables"] == [1], support  # x eliminated by the constraint
    assert support["degrees"] == {"1": 2}


def test_placebo_dimension_excluded_exactly():
    """A variable absent from the normal form is absent from the measurement language —
    the continuous analogue of the finite placebo exclusion."""
    r = ring("x", "y", "z")
    ideal = boolean_ideal(r)
    language = measurement_language(r, ideal, {"q": {(1, 1, 0): Fraction(3), (0, 1, 0): Fraction(2)}})
    assert language["minimal_language"] == [0, 1]
    assert 2 not in language["minimal_language"]  # z excluded exactly
    assert language["evidence"] == "P0"


def test_quotient_degree_semantics_differ_from_boolean():
    """Beyond boolean: x^3 = x (ternary points -1,0,1) caps degrees at 2, not 1 —
    the quotient-ring degree is the language's resolution measure."""
    r = ring("x",)
    ideal = Ideal(r, [{(3,): Fraction(1), (1,): Fraction(-1)}])
    support = quotient_support(ideal, {(5,): Fraction(1)})  # x^5 = x^3 x^2 -> x x^2 = x^3 = x... check: x^5->x^3->x
    nf = ideal.normal({(5,): Fraction(1)})
    assert nf == {(1,): Fraction(1)}  # x^5 = x^(3+2) = x*x^2 = x^3 = x
    support2 = quotient_support(ideal, {(2,): Fraction(1)})
    assert support2["degrees"] == {"0": 2}  # x^2 is irreducible here: degree 2 survives


def test_zero_polynomial_has_empty_language():
    r = ring("x", "y")
    ideal = boolean_ideal(r)
    # x^2 - x vanishes modulo the boolean ideal itself
    support = quotient_support(ideal, {(2, 0): Fraction(1), (1, 0): Fraction(-1)})
    assert support["variables"] == []
    assert support["monomial_count"] == 0


def test_order_dependence_boundary_demonstrated():
    """Demonstrate why a single monomial order is a surface projection of the quotient ring:
    with x largest, x^2+y reduces mod <x^2+y^2-1> to 1-y^2+y (support {y} — x eliminated).
    With y largest, no reduction applies (support {x,y}). Both are valid normal forms under
    their respective orders; elimination-order search in ``minimal_language.py`` resolves
    intrinsic subset-minimality across all variable subsets."""
    constraint_xy = {(2, 0): Fraction(1), (0, 2): Fraction(1), (0, 0): Fraction(-1)}
    ideal_xy = Ideal(ring("x", "y"), [constraint_xy])
    support_xy = quotient_support(ideal_xy, {(2, 0): Fraction(1), (0, 1): Fraction(1)})
    assert support_xy["variables"] == [1]  # x eliminated: favorable order exposes it

    # same ideal, y now the leading variable — polynomials reindexed accordingly
    constraint_yx = {(2, 0): Fraction(1), (0, 2): Fraction(1), (0, 0): Fraction(-1)}  # y^2+x^2-1, y leading
    ideal_yx = Ideal(ring("y", "x"), [constraint_yx])
    # question: x^2 + y reindexed to (y,x) coordinates: y^0 x^2 -> monomial (0,2); y -> (1,0)
    nf_yx = ideal_yx.normal({(0, 2): Fraction(1), (1, 0): Fraction(1)})
    support_yx = quotient_support(ideal_yx, {(0, 2): Fraction(1), (1, 0): Fraction(1)})
    assert support_yx["variables"] == [0, 1], (nf_yx, support_yx)  # no reduction: order hides eliminability


def test_intrinsic_independence_circle_case():
    """Rabinowitsch elimination decision: on the circle x^2+y^2=1, x^2+y is a function of y
    alone (x^2 = 1-y^2) — intrinsically independent of x, which the unfavorable order hid
    in the normal-form surface test. The elimination procedure sees through the order."""
    from atlas_runtime.specimens.continuous_language import independent_intrinsic
    r = ring("x", "y")
    constraint = {(2, 0): Fraction(1), (0, 2): Fraction(1), (0, 0): Fraction(-1)}
    result = independent_intrinsic(r, [constraint], {(2, 0): Fraction(1), (0, 1): Fraction(1)}, 0)
    assert result["independent"] is True, result
    assert result["evidence"] == "P0"


def test_intrinsic_independence_negative_control():
    """x+y on the same circle genuinely depends on x (the sign of x is not determined by y) —
    the procedure must not cry independence."""
    from atlas_runtime.specimens.continuous_language import independent_intrinsic
    r = ring("x", "y")
    constraint = {(2, 0): Fraction(1), (0, 2): Fraction(1), (0, 0): Fraction(-1)}
    result = independent_intrinsic(r, [constraint], {(1, 0): Fraction(1), (0, 1): Fraction(1)}, 0)
    assert result["independent"] is False, result
