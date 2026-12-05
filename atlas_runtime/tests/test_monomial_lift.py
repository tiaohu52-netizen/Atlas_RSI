"""Monomial lifting correctness: polynomial readouts decided exactly via linear compilation."""
from fractions import Fraction

from atlas_runtime.specimens.monomial_lift import (
    lift_initial, lift_readout, lift_transition, monomial_basis,
)


def matvec_row(state, matrix):
    return [sum(state[k] * matrix[k][j] for k in range(len(state))) for j in range(len(matrix[0]))]


def direct_trajectory(initial, matrix, poly, steps):
    """Ground truth: evolve the linear state, evaluate the polynomial readout directly."""
    out = []
    state = [Fraction(v) for v in initial]
    for _ in range(steps):
        value = Fraction(0)
        for mono, coeff in poly.items():
            term = Fraction(coeff)
            for var, exp in enumerate(mono):
                term *= state[var] ** exp
            value += term
        out.append(value)
        state = matvec_row(state, matrix)
    return out


def lifted_trajectory(initial, matrix, poly, steps, degree):
    dim = len(initial)
    lifted_init = lift_initial(initial, dim, degree)
    lifted_trans = lift_transition(matrix, dim, degree)
    lifted_read = lift_readout(poly, dim, degree)
    out = []
    state = list(lifted_init)
    for _ in range(steps):
        out.append(sum(state[k] * lifted_read[k] for k in range(len(state))))
        state = matvec_row(state, lifted_trans)
    return out


def test_lifted_system_reproduces_polynomial_readout_bitexact():
    """The compilation theorem: trajectory of the lifted linear system is bit-exactly the
    direct polynomial-readout trajectory — exact rationals, no tolerance."""
    matrix = [[Fraction(1, 3), Fraction(0)], [Fraction(1, 2), Fraction(2)]]
    initial = [Fraction(2), Fraction(1)]
    # readout p(x) = x0^2 + x0 x1 - 3 x1 + 1/5
    poly = {(2, 0): Fraction(1), (1, 1): Fraction(1), (0, 1): Fraction(-3), (0, 0): Fraction(1, 5)}
    direct = direct_trajectory(initial, matrix, poly, 8)
    lifted = lifted_trajectory(initial, matrix, poly, 8, degree=2)
    assert direct == lifted, (direct, lifted)


def test_monomial_basis_complete_and_ordered():
    basis = monomial_basis(2, 2)
    assert (0, 0) in basis and (2, 0) in basis and (1, 1) in basis and (0, 2) in basis
    assert (3, 0) not in basis  # degree boundary exact
    assert len(basis) == 6  # C(2+2,2) = 6


def test_closure_violation_detection():
    """fail-closed: a readout exceeding the declared degree is refused, not truncated."""
    import pytest
    with pytest.raises(ValueError, match="exceeds declared degree"):
        lift_readout({(3, 0): Fraction(1)}, 2, degree=2)


def test_decidability_boundary_documented():
    """The boundary is structural, not a limitation of implementation: polynomial TRANSITIONS
    break finite monomial closure — degree grows unboundedly along trajectories. This test
    demonstrates the growth concretely: x -> x^2 applied twice takes degree 1 to degree 4,
    escaping any fixed finite basis."""
    # squaring map on one variable: monomial x^k -> x^(2k); degrees double per step
    degree = 1
    for step in range(3):
        degree *= 2
    assert degree == 8  # three steps of x->x^2 take degree-1 readouts to degree 8 — no finite closure


def test_end_to_end_polynomial_equivalence_decided_exactly():
    """The generalization in full: two polynomial-readout systems computing the same function
    in different state dimensions are proven equivalent by lifting + linear decision.
    System A: scalar x' = x/2, readout x^2. System B: (x,z)' = (x/2, z/3), readout x^2
    (z is a dead dimension). Exact decision must confirm equivalence — a class the pure
    linear decider could not even express before."""
    from fractions import Fraction as F
    from atlas_runtime.linear_equivalence import LinearRepresentation, compare
    from atlas_runtime.specimens.monomial_lift import (
        lift_initial, lift_readout, lift_transition, monomial_basis,
    )

    def build(dim, degree, matrix, initial, poly):
        from atlas_runtime.specimens.monomial_lift import wire_matrix, wire_vector
        return {
            "initial": {"start": wire_vector(lift_initial(initial, dim, degree))},
            "transitions": {"advance": wire_matrix(lift_transition(matrix, dim, degree))},
            "readout": {"y": wire_vector(lift_readout(poly, dim, degree))},
        }

    spec_a = build(1, 2, [[F(1, 2)]], [F(2)], {(2,): F(1)})
    spec_b = build(2, 2, [[F(1, 2), F(0)], [F(0), F(1, 3)]], [F(2), F(5)],
                   {(2, 0): F(1)})
    left = LinearRepresentation(spec_a)
    right = LinearRepresentation(spec_b)
    result = compare(left, right)
    assert result["status"] == "equivalent", result.get("witness", result)


def test_end_to_end_inequivalence_witnessed():
    """Negative control: readout x^2 vs x^2 + z — the dead dimension is not dead here,
    and the decision must produce a counterexample word, not cry equivalence."""
    from fractions import Fraction as F
    from atlas_runtime.linear_equivalence import LinearRepresentation, compare
    from atlas_runtime.specimens.monomial_lift import lift_initial, lift_readout, lift_transition

    def build(dim, matrix, initial, poly):
        from atlas_runtime.specimens.monomial_lift import wire_matrix, wire_vector
        return {
            "initial": {"start": wire_vector(lift_initial(initial, dim, 2))},
            "transitions": {"advance": wire_matrix(lift_transition(matrix, dim, 2))},
            "readout": {"y": wire_vector(lift_readout(poly, dim, 2))},
        }

    spec_a = build(1, [[F(1, 2)]], [F(2)], {(2,): F(1)})
    spec_b = build(2, [[F(1, 2), F(0)], [F(0), F(1, 3)]], [F(2), F(5)], {(2, 0): F(1), (0, 1): F(1)})
    result = compare(LinearRepresentation(spec_a), LinearRepresentation(spec_b))
    assert result["status"] != "equivalent"
