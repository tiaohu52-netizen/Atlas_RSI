"""Minimal measurement language for continuous parameterized polynomial models.

Core construction: the finite boolean case is a SPECIAL CASE of quotient-ring reduction.
Multilinear reduction is exactly normal-form computation modulo the boolean ideal
B = <x_i^2 - x_i> — and since x_i^2 > x_i in every monomial order, the boolean Gröbner
basis is order-independent, which is why the finite minimal language is intrinsic.

Generalization (operative definition): for constraint ideal I, the measurement language
of a question f is the support of the normal form NF_I(f). Theorem boundaries, honestly
stated:

  * boolean/zero-dimensional boolean-like ideals: support is intrinsic (order-independent);
  * general ideals: normal forms depend on monomial order — the support is then the
    canonical surface notion relative to the ring's fixed order, not an intrinsic invariant.
    The intrinsic question (does [f] have a var-free representative in R/I) is
    elimination-theoretic and NOT decided here — documented as the open boundary.
"""

from fractions import Fraction

from .polynomial import Ideal, Ring


def boolean_ideal(ring):
    """The boolean ideal <x_i^2 - x_i> over all ring variables."""
    constraints = []
    for index in range(len(ring.variables)):
        monomial_sq = tuple(2 if j == index else 0 for j in range(len(ring.variables)))
        monomial_ln = tuple(1 if j == index else 0 for j in range(len(ring.variables)))
        constraints.append({monomial_sq: Fraction(1), monomial_ln: Fraction(-1)})
    return Ideal(ring, constraints)


def normal_form(ideal, poly):
    """The canonical remainder of poly modulo the ideal — the continuous analogue of
    multilinear reduction."""
    return ideal.normal(poly)


def quotient_support(ideal, poly):
    """The measurement language of poly modulo the ideal: which variables appear in the
    normal form, with per-variable maximal degree (the quotient-ring degree semantics —
    degree in the quotient is well-defined because normal forms are canonical)."""
    nf = ideal.normal(poly)
    support = {}
    for monomial in nf:
        for index, exponent in enumerate(monomial):
            if exponent:
                support[index] = max(support.get(index, 0), exponent)
    return {
        "variables": sorted(support),
        "degrees": {str(index): support[index] for index in sorted(support)},
        "monomial_count": len(nf),
        "normal_form": {str(monomial): str(coefficient) for monomial, coefficient in sorted(nf.items())},
    }


def measurement_language(ring, ideal, questions):
    """The minimal measurement language of a family of questions: union of quotient
    supports, with per-question breakdown. 'Minimal' in the same sense as the finite case:
    variables outside the support provably cannot affect the answer — evaluation of the
    normal form never reads them."""
    per_question = []
    union = set()
    for name, poly in questions.items():
        support = quotient_support(ideal, poly)
        per_question.append({"question": name, **support})
        union.update(support["variables"])
    return {
        "format": "atlas-continuous-measurement-language-v1",
        "evidence": "P0",
        "semantics": "support of the ideal normal form — variables outside provably cannot affect "
                     "answers because evaluation of the remainder never reads them",
        "order_dependence": "intrinsic for boolean-like ideals; surface-canonical otherwise",
        "variables": list(ring.variables),
        "minimal_language": sorted(union),
        "language_size": len(union),
        "per_question": per_question,
    }


def independent_intrinsic(ring, ideal_constraints, poly, var_index, extra_limits=None):
    """Intrinsic independence, elimination-theoretic decision (Rabinowitsch trick).

    Question: does [f] in R/I have a representative free of x_i? Geometric formulation:
    f is constant on the fibers of the projection eliminating x_i, restricted to V(I).
    Algebraic form: f(x) - f(x') vanishes whenever x, x' in V(I) agree on all non-i
    coordinates — i.e. f(x) - f(x') lies in the radical of M = I(x) + I(x') + <x_j - x'_j : j != i>.
    Radical membership is decided exactly by Rabinowitsch: g in rad(M) iff the ideal
    M + <1 - t*g> is inconsistent, and inconsistency is field-extension independent.

    Theorem boundary, honestly stated: this decides FUNCTION-level independence on the
    variety. For radical ideals it coincides with algebraic independence in R/I
    (Nullstellensatz); for non-radical ideals the notions can differ — the geometric
    test is then the weaker statement. Cost is a Gröbner basis over 2n+1 variables:
    BudgetExceeded is the honest answer when the problem outgrows the budget.
    """
    n = len(ring.variables)
    doubled_vars = (tuple(f"x{j}" for j in range(n)) + tuple(f"xp{j}" for j in range(n)) + ("t",))
    limits = dict(ring.limits)
    limits["operations_used"] = 0
    if extra_limits:
        limits.update(extra_limits)
    big = Ring(doubled_vars, limits)

    def embed(poly, offset):
        return {tuple(list(m[:n]) + [0] * n + [0]) if offset == 0 else tuple([0] * n + list(m[:n]) + [0]): v
                for m, v in poly.items()}

    def shift(mon):
        return tuple(list(mon[:n]) + [0] * (n + 1))

    constraints = []
    for constraint in ideal_constraints:
        constraints.append(embed(constraint, 0))
        constraints.append(embed(constraint, 1))
    for j in range(n):
        if j == var_index:
            continue
        mono_x = shift(tuple(1 if k == j else 0 for k in range(n)))
        mono_xp = tuple([0] * n + [1 if k == j else 0 for k in range(n)] + [0])
        constraints.append({mono_x: Fraction(1), mono_xp: Fraction(-1)})
    # Rabinowitsch: 1 - t*(f(x) - f(x'))
    f_x = embed(poly, 0)
    f_xp = embed(poly, 1)
    difference = dict(f_x)
    for monomial, value in f_xp.items():
        difference[monomial] = difference.get(monomial, Fraction(0)) - value
        if not difference[monomial]:
            del difference[monomial]
    t_mono = tuple([0] * (2 * n) + [1])
    rabinowitsch = {tuple(a + b for a, b in zip(t_mono, m)): -v for m, v in difference.items()}
    rabinowitsch[tuple([0] * (2 * n + 1))] = Fraction(1)
    constraints.append(rabinowitsch)
    test_ideal = Ideal(big, constraints)
    return {
        "independent": test_ideal.inconsistent,
        "semantics": "function-level independence on the variety (Rabinowitsch radical membership); "
                     "coincides with algebraic independence in R/I for radical ideals",
        "pairs_used": test_ideal.pairs_used,
        "evidence": "P0",
    }
