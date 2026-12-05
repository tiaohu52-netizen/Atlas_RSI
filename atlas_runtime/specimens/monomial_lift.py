"""Exact rational equivalence beyond linear state representations: monomial lifting.

Generalization theorem: linear transitions + polynomial readout is exactly decidable,
because degree-<=d monomials of the state evolve within themselves under linear transitions
(each monomial maps to a degree-<=d polynomial in the same finite monomial basis). The
polynomial-readout system therefore compiles to a LARGER LINEAR SYSTEM — the lifted state
is the vector of all monomials up to the readout degree — and the existing exact linear
equivalence decision applies verbatim.

Boundary, honestly stated: the closure requires TRANSITIONS to remain linear. Polynomial
transitions break the finite monomial closure (degrees grow unboundedly along trajectories)
and equivalence enters undecidable territory in general — the lift is not a trick that
keeps working; it marks the exact decidability boundary.
"""
from fractions import Fraction
from itertools import combinations_with_replacement


def monomial_basis(dim, degree):
    """All monomials of total degree <= `degree` in `dim` variables, as exponent tuples,
    ordered by (total degree, tuple) for determinism. Includes the constant monomial."""
    basis = []
    for total in range(degree + 1):
        for positions in combinations_with_replacement(range(dim), total):
            mono = [0] * dim
            for p in positions:
                mono[p] += 1
            basis.append(tuple(mono))
    return sorted(set(basis), key=lambda m: (sum(m), m))


def lift_transition(matrix, dim, degree):
    """Lift a linear transition matrix (dim x dim, exact rationals) to its action on the
    monomial basis of degree <= `degree`. Row-vector convention matching linear_equivalence:
    state' = state @ matrix; a monomial m(x) maps to m(x @ matrix) expanded in the basis."""
    basis = monomial_basis(dim, degree)
    index = {mono: i for i, mono in enumerate(basis)}
    size = len(basis)
    lifted = [[Fraction(0) for _ in range(size)] for _ in range(size)]
    for row, mono in enumerate(basis):
        # m(x @ M) = prod_i (sum_k x_k M[k][i])^mono[i] — expand multinomially
        terms = {tuple([0] * dim): Fraction(1)}
        for var in range(dim):
            power = mono[var]
            for _ in range(power):
                # multiply current expansion by (sum_k x_k M[k][var])
                updated = {}
                for t_mono, t_coeff in terms.items():
                    for k in range(dim):
                        entry = matrix[k][var]
                        if not entry:
                            continue
                        new_mono = list(t_mono)
                        new_mono[k] += 1
                        new_mono = tuple(new_mono)
                        updated[new_mono] = updated.get(new_mono, Fraction(0)) + t_coeff * entry
                terms = updated
        for t_mono, t_coeff in terms.items():
            col = index.get(t_mono)
            if col is None:
                raise ValueError(f"monomial {t_mono} escaped the degree-{degree} basis — closure violated")
            # row-vector convention: val'[m] = sum_t val[t] L[t][m], and val'[m] = sum_t E[m][t] val[t],
            # so L[t][m] = E[m][t] — the expansion coefficient of monomial t in m(x') sits at [t][m].
            lifted[col][row] = t_coeff
    return lifted


def lift_readout(poly, dim, degree):
    """A polynomial readout as a column vector in the monomial basis.
    poly: {monomial_tuple: coefficient}."""
    basis = monomial_basis(dim, degree)
    index = {mono: i for i, mono in enumerate(basis)}
    column = [Fraction(0) for _ in basis]
    for mono, coeff in poly.items():
        if sum(mono) > degree:
            raise ValueError(f"readout monomial {mono} exceeds declared degree {degree}")
        column[index[mono]] = Fraction(coeff)
    return column


def lift_initial(state, dim, degree):
    """A concrete initial state vector lifts to its monomial evaluations."""
    basis = monomial_basis(dim, degree)
    lifted = []
    for mono in basis:
        value = Fraction(1)
        for var, exp in enumerate(mono):
            value *= Fraction(state[var]) ** exp
        lifted.append(value)
    return lifted


def wire_value(value):
    """Serialize an exact rational to the wire format linear-equivalence accepts."""
    value = Fraction(value)
    if value.denominator == 1:
        return value.numerator
    return f"{value.numerator}/{value.denominator}"


def wire_vector(values):
    return [wire_value(v) for v in values]


def wire_matrix(rows):
    return [[wire_value(v) for v in row] for row in rows]


def _poly_mul(a, b):
    out = {}
    for ma, ca in a.items():
        for mb, cb in b.items():
            mono = tuple(p + q for p, q in zip(ma, mb))
            value = out.get(mono, Fraction(0)) + ca * cb
            if value:
                out[mono] = value
            else:
                out.pop(mono, None)
    return out


def _poly_pow(poly, power, dim):
    result = {tuple([0] * dim): Fraction(1)}
    base = poly
    while power:
        if power & 1:
            result = _poly_mul(result, base)
        power >>= 1
        if power:
            base = _poly_mul(base, base)
    return result


def _compose_monomial(mono, transitions, dim, degree):
    terms = {tuple([0] * dim): Fraction(1)}
    for var in range(dim):
        if mono[var]:
            terms = _poly_mul(terms, _poly_pow(transitions[var], mono[var], dim))
        if any(sum(m) > degree for m in terms):
            return None
    return terms


def lift_polynomial_transition(transitions, dim, degree):
    polys = []
    for poly in transitions:
        cleaned = {}
        for mono, coeff in poly.items():
            key = tuple(mono)
            value = cleaned.get(key, Fraction(0)) + Fraction(coeff)
            if value:
                cleaned[key] = value
            else:
                cleaned.pop(key, None)
        polys.append(cleaned)
    basis = monomial_basis(dim, degree)
    index = {mono: i for i, mono in enumerate(basis)}
    size = len(basis)
    lifted = [[Fraction(0) for _ in range(size)] for _ in range(size)]
    for row, mono in enumerate(basis):
        terms = _compose_monomial(mono, polys, dim, degree)
        if terms is None:
            return None
        for t_mono, t_coeff in terms.items():
            lifted[index[t_mono]][row] = t_coeff
    return lifted


def lift_affine_transition(matrix, offset, dim, degree):
    zero = tuple([0] * dim)
    transitions = []
    for var in range(dim):
        poly = {}
        for k in range(dim):
            entry = Fraction(matrix[k][var])
            if entry:
                mono = tuple(1 if j == k else 0 for j in range(dim))
                poly[mono] = poly.get(mono, Fraction(0)) + entry
        constant = Fraction(offset[var])
        if constant:
            poly[zero] = poly.get(zero, Fraction(0)) + constant
        transitions.append(poly)
    return lift_polynomial_transition(transitions, dim, degree)
