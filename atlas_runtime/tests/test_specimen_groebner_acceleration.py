import random
from fractions import Fraction

import pytest

from atlas_runtime.specimens.polynomial import BudgetExceeded, Ideal, Ring

LIMITS = {"max_variables": 12, "max_operations": 10_000_000, "max_coefficient_bits": 4096,
          "max_constraints": 32, "max_groebner_basis": 128, "max_groebner_pairs": 4096,
          "max_terms": 4096, "max_degree": 32}


def term(n, powers, value=1):
    monomial = [0] * n
    for index, exponent in powers.items():
        monomial[index] = exponent
    return {tuple(monomial): Fraction(value)}


def add(left, right, sign=1):
    out = dict(left)
    for monomial, value in right.items():
        updated = out.get(monomial, Fraction(0)) + sign * value
        if updated:
            out[monomial] = updated
        else:
            out.pop(monomial, None)
    return out


def mixed_ideal():
    n = 10
    names = tuple(f"x{i}" for i in range(n))
    constraints = [add(term(n, {i: 2}), term(n, {i: 1}, -1)) for i in range(8)]
    constraints.append(add(term(n, {8: 2}), term(n, {9: 1}, -1)))
    constraints.append(add(term(n, {9: 2}), term(n, {8: 1}, -1)))
    constraints.append(add(term(n, {0: 1, 8: 1}), term(n, {1: 1}, -1)))
    return names, constraints


def reference_normal(poly, basis):
    remainder = {}
    pending = dict(poly)
    while pending:
        monomial = max(pending)
        coefficient = pending[monomial]
        divisor = next((g for g in basis
                        if all(a <= b for a, b in zip(max(g), monomial))), None)
        if divisor is None:
            remainder[monomial] = coefficient
            del pending[monomial]
            continue
        lead = max(divisor)
        factor = coefficient / divisor[lead]
        for t, value in divisor.items():
            child = tuple(a + b - c for a, b, c in zip(t, monomial, lead))
            updated = pending.get(child, Fraction(0)) - factor * value
            if updated:
                pending[child] = updated
            else:
                pending.pop(child, None)
    return remainder


def sample_polys(n, seed):
    rng = random.Random(seed)
    polys = [{tuple(1 if j == i else 0 for j in range(n)): Fraction(1)} for i in range(n)]
    for _ in range(12):
        poly = {}
        for _ in range(rng.randint(1, 5)):
            monomial = tuple(rng.randint(0, 3) for _ in range(n))
            poly[monomial] = poly.get(monomial, Fraction(0)) + Fraction(rng.randint(-4, 4))
        polys.append({m: c for m, c in poly.items() if c})
    return polys


def test_divisor_index_matches_linear_scan_normal_forms():
    cases = [
        (("x", "y"), [add(add(term(2, {0: 2}), term(2, {1: 2})), term(2, {}, -1)),
                      add(term(2, {0: 1, 1: 1}), term(2, {}, -1))]),
        (tuple(f"x{i}" for i in range(8)),
         [add(term(8, {i: 2}), term(8, {i: 1}, -1)) for i in range(8)]),
        mixed_ideal(),
    ]
    for names, constraints in cases:
        ideal = Ideal(Ring(names, dict(LIMITS)), constraints)
        for poly in sample_polys(len(names), seed=11):
            assert ideal.normal(poly) == reference_normal(poly, ideal.basis)


def test_tail_reduction_preserves_ideal_and_index_stability():
    names, constraints = mixed_ideal()
    ideal = Ideal(Ring(names, dict(LIMITS)), constraints)
    for constraint in constraints:
        assert ideal.normal(constraint) == {}
    leads = [max(g) for g in ideal.basis]
    assert leads == ideal._leads
    for lead in leads:
        assert ideal._lead_index[lead] == leads.index(lead)
    for i, g in enumerate(ideal.basis):
        for monomial in g:
            if monomial == leads[i]:
                continue
            for j in range(i + 1, len(leads)):
                assert not all(a <= b for a, b in zip(leads[j], monomial))
    for poly in sample_polys(len(names), seed=5):
        once = ideal.normal(poly)
        assert ideal.normal(once) == once


def test_pair_budget_still_fail_closed():
    names, constraints = mixed_ideal()
    with pytest.raises(BudgetExceeded) as exc:
        Ideal(Ring(names, {**LIMITS, "max_groebner_pairs": 1}), constraints)
    assert exc.value.details == {"limit": "max_groebner_pairs", "actual": 2, "allowed": 1}
    with pytest.raises(BudgetExceeded) as exc:
        Ideal(Ring(names, {**LIMITS, "max_groebner_basis": 2}), constraints)
    assert exc.value.details["limit"] == "max_groebner_basis"