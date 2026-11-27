import json
import sys
import time
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from atlas_runtime.specimens.polynomial import BudgetExceeded, Ideal, Ring

LIMITS = {"max_variables": 16, "max_operations": 100_000_000, "max_coefficient_bits": 65536,
          "max_constraints": 64, "max_groebner_basis": 512, "max_groebner_pairs": 100_000,
          "max_terms": 8192, "max_degree": 64}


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


def conic_family():
    circle = add(add(term(2, {0: 2}), term(2, {1: 2})), term(2, {}, -1))
    hyperbola = add(term(2, {0: 1, 1: 1}), term(2, {}, -1))
    return ("x", "y"), [circle, hyperbola]


def boolean_family(count=7):
    names = tuple(f"x{i}" for i in range(count))
    constraints = [add(term(count, {i: 2}), term(count, {i: 1}, -1)) for i in range(count)]
    return names, constraints


def quotient_family():
    n = 10
    names = tuple(f"x{i}" for i in range(n))
    constraints = [add(term(n, {i: 2}), term(n, {i: 1}, -1)) for i in range(8)]
    constraints.append(add(term(n, {8: 2}), term(n, {9: 1}, -1)))
    constraints.append(add(term(n, {9: 2}), term(n, {8: 1}, -1)))
    constraints.append(add(term(n, {0: 1, 8: 1}), term(n, {1: 1}, -1)))
    return names, constraints


def naive_leading(poly):
    monomial = max(poly)
    return monomial, poly[monomial]


def naive_normal(poly, basis):
    remainder = {}
    pending = dict(poly)
    while pending:
        monomial = max(pending)
        coefficient = pending[monomial]
        divisor = next((g for g in basis
                        if all(a <= b for a, b in zip(naive_leading(g)[0], monomial))), None)
        if divisor is None:
            remainder[monomial] = coefficient
            del pending[monomial]
            continue
        lead, leading_coefficient = naive_leading(divisor)
        factor = coefficient / leading_coefficient
        for t, value in divisor.items():
            child = tuple(a + b - c for a, b, c in zip(t, monomial, lead))
            updated = pending.get(child, Fraction(0)) - factor * value
            if updated:
                pending[child] = updated
            else:
                pending.pop(child, None)
    return {m: c for m, c in remainder.items() if c}


def naive_s(left, right):
    left_lead, left_coefficient = naive_leading(left)
    right_lead, right_coefficient = naive_leading(right)
    common = tuple(max(a, b) for a, b in zip(left_lead, right_lead))
    out = {}
    for t, value in left.items():
        monomial = tuple(a + b - c for a, b, c in zip(t, common, left_lead))
        out[monomial] = out.get(monomial, Fraction(0)) + value / left_coefficient
    for t, value in right.items():
        monomial = tuple(a + b - c for a, b, c in zip(t, common, right_lead))
        out[monomial] = out.get(monomial, Fraction(0)) - value / right_coefficient
    return {m: c for m, c in out.items() if c}


def naive_basis(constraints, pair_limit, n):
    basis = []
    for constraint in constraints:
        if constraint:
            lead, coefficient = naive_leading(constraint)
            basis.append({m: c / coefficient for m, c in constraint.items()})
    pairs = [(i, j) for i in range(len(basis)) for j in range(i + 1, len(basis))]
    pairs_used = 0
    while pairs:
        i, j = pairs.pop(0)
        pairs_used += 1
        if pairs_used > pair_limit:
            raise BudgetExceeded("max_groebner_pairs", pairs_used, pair_limit)
        reduced = naive_normal(naive_s(basis[i], basis[j]), basis)
        if not reduced:
            continue
        if reduced == {(0,) * n: Fraction(1)}:
            return basis, pairs_used, True
        lead, coefficient = naive_leading(reduced)
        index = len(basis)
        basis.append({m: c / coefficient for m, c in reduced.items()})
        pairs.extend((other, index) for other in range(index))
    return basis, pairs_used, False


def same_ideal(left_basis, right_basis, optimized):
    for g in left_basis:
        if naive_normal(g, right_basis):
            return False
        if optimized.normal(g):
            return False
    for g in right_basis:
        if naive_normal(g, left_basis):
            return False
    return True


def run_family(family, names, constraints):
    n = len(names)
    start = time.perf_counter()
    naive, naive_pairs, naive_inconsistent = naive_basis(constraints, LIMITS["max_groebner_pairs"], n)
    naive_seconds = time.perf_counter() - start
    start = time.perf_counter()
    ring = Ring(names, dict(LIMITS))
    optimized = Ideal(ring, constraints)
    optimized_seconds = time.perf_counter() - start
    assert naive_inconsistent == optimized.inconsistent
    equal = same_ideal(naive, optimized.basis, optimized)
    assert equal, family
    for constraint in constraints:
        assert not optimized.normal(constraint)
        assert not naive_normal(constraint, naive)
    return {
        "family": family,
        "variables": n,
        "naive_pairs": naive_pairs,
        "optimized_pairs": optimized.pairs_used,
        "naive_seconds": round(naive_seconds, 6),
        "optimized_seconds": round(optimized_seconds, 6),
        "basis_size": len(optimized.basis),
        "result_equal": equal,
    }


def run_budget_case(names, constraints, allowed):
    n = len(names)
    try:
        naive_basis(constraints, allowed, n)
        naive_exceeded = False
    except BudgetExceeded as exc:
        naive_exceeded = True
        naive_details = exc.details
    try:
        Ideal(Ring(names, {**LIMITS, "max_groebner_pairs": allowed}), constraints)
        optimized_exceeded = False
    except BudgetExceeded as exc:
        optimized_exceeded = True
        optimized_details = exc.details
    assert naive_exceeded and optimized_exceeded
    assert naive_details["limit"] == optimized_details["limit"] == "max_groebner_pairs"
    assert naive_details["allowed"] == optimized_details["allowed"] == allowed
    return {
        "family": "budget_fail_closed",
        "variables": n,
        "limit": "max_groebner_pairs",
        "allowed": allowed,
        "naive_exceeded": naive_exceeded,
        "optimized_exceeded": optimized_exceeded,
        "fail_closed_consistent": True,
    }


def main():
    families = [
        ("conic",) + conic_family(),
        ("boolean",) + boolean_family(),
        ("quotient10",) + quotient_family(),
    ]
    records = [run_family(family, names, constraints) for family, names, constraints in families]
    budget_names, budget_constraints = quotient_family()
    budget = run_budget_case(budget_names, budget_constraints, 2)
    report = {"families": records, "budget_fail_closed": budget}
    out = Path(__file__).resolve().parent.parent / "work" / "groebner-speedup-20261127" / "consumption.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for record in records:
        print(f"{record['family']}: naive_pairs={record['naive_pairs']} "
              f"optimized_pairs={record['optimized_pairs']} "
              f"naive_seconds={record['naive_seconds']} "
              f"optimized_seconds={record['optimized_seconds']} "
              f"basis_size={record['basis_size']} result_equal={record['result_equal']}")
    print(f"budget_fail_closed: allowed={budget['allowed']} consistent={budget['fail_closed_consistent']}")
    print(out)


if __name__ == "__main__":
    main()