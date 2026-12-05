"""Minimal measurement languages in quotient rings — exact subset-minimality.

The normal-form support under one monomial order gives AN answer to "which variables
does the question need", but not the minimal one: on the circle x²+y²=1, the question
x² rewrites to 1-y² — the support depends on the order, and neither single order reveals
that EITHER {x} OR {y} alone suffices.

True minimality: a variable set S suffices for question q modulo ideal I iff there exists
h in k[S] with q−h in I — the function q on the variety factors through the S-coordinates.
Algorithmic test (elimination theory): compute the normal form of q modulo I under an
order eliminating the complement of S; q is expressible iff that normal form lies in k[S].

Subset search is ascending in size — complexity honest: exponential in the worst case,
bounded by ring variable count. Every answer carries its certificate: the rewriting h
when expressible, or the obstruction monomial when not.
"""

from fractions import Fraction
from itertools import combinations

from .continuous_language import boolean_ideal
from .polynomial import Ideal, Ring


def expressible_in(ring, ideal, poly, subset, max_degree=None, max_terms=None, extra_limits=None):
    """Test whether poly modulo ideal is expressible using only variables in subset.
    Returns (expressible, certificate) — certificate is the normal form restricted to
    subset variables, or the obstruction monomials involving outside variables.

    Optional ``max_degree``, ``max_terms``, and ``extra_limits`` override ``ring.limits``
    for the elimination computation so larger domains are controlled by explicit budgets."""
    limits = dict(ring.limits)
    limits["operations_used"] = 0
    if max_degree is not None:
        limits["max_degree"] = max_degree
    if max_terms is not None:
        limits["max_terms"] = max_terms
    if extra_limits:
        limits.update(extra_limits)
    outside = [i for i in range(len(ring.variables)) if i not in subset]
    if not outside:
        if extra_limits or max_degree is not None or max_terms is not None:
            ring_local = Ring(ring.variables, limits)
            nf = Ideal(ring_local, ideal.constraints).normal(poly)
        else:
            nf = ideal.normal(poly)
        return True, {"rewriting": nf}
    # elimination order: outside variables larger than subset variables.
    # implemented by variable permutation — rebuild the ring with outside variables first
    perm = outside + sorted(subset)
    inv = [perm.index(i) for i in range(len(ring.variables))]

    def remap(poly_dict, forward):
        out = {}
        for monomial, coefficient in poly_dict.items():
            new_mon = [0] * len(monomial)
            for old_index, exponent in enumerate(monomial):
                target = perm[old_index] if forward else inv[old_index]
                new_mon[target] = exponent
            out[tuple(new_mon)] = coefficient
        return out

    ring_perm = Ring(tuple(ring.variables[i] for i in perm), limits)
    constraints_perm = [remap(c, forward=True) for c in ideal.constraints]
    ideal_perm = Ideal(ring_perm, constraints_perm)
    poly_perm = remap(poly, forward=True)
    nf_perm = ideal_perm.normal(poly_perm)
    # subset variables occupy positions len(outside)..end in the permuted ring
    obstruction = {mon: c for mon, c in nf_perm.items()
                   if any(mon[i] for i in range(len(outside)))}
    if obstruction:
        return False, {"obstruction_monomials": {str(m): str(c) for m, c in obstruction.items()}}
    rewriting = remap(nf_perm, forward=False)
    return True, {"rewriting": rewriting}


def _relevant_variables(ring, ideal, poly):
    relevant = set()
    for monomial in poly:
        relevant.update(index for index, power in enumerate(monomial) if power)
    for constraint in ideal.constraints:
        for monomial in constraint:
            relevant.update(index for index, power in enumerate(monomial) if power)
    return sorted(relevant)


def minimal_language(ring, ideal, poly, extra_limits=None, max_subset_size=None):
    """The exact minimal measurement language: smallest variable subsets sufficing for
    poly modulo ideal. Returns ALL minimal subsets — minimality is not unique in general
    ({x} or {y} on the circle), and the non-uniqueness is mathematical content."""
    candidates = _relevant_variables(ring, ideal, poly)
    limit = len(candidates) if max_subset_size is None else min(len(candidates), max_subset_size)
    for size in range(0, limit + 1):
        minimal = []
        for subset in combinations(candidates, size):
            ok, certificate = expressible_in(ring, ideal, poly, set(subset), extra_limits=extra_limits)
            if ok:
                minimal.append({"variables": sorted(subset), "certificate_keys": list(certificate)})
        if minimal:
            return {
                "minimal_size": size,
                "minimal_subsets": minimal,
                "unique": len(minimal) == 1,
                "semantics": "smallest measurement languages — question factors through these coordinates",
            }
    return {"minimal_size": None, "semantics": "unreachable within tested subset size bound"}


def _format_poly(ring, poly):
    if not poly:
        return "0"
    parts = []
    for monomial, coefficient in sorted(poly.items()):
        names = [f"{ring.variables[i]}^{e}" if e > 1 else ring.variables[i]
                 for i, e in enumerate(monomial) if e]
        parts.append(f"{coefficient}·{'*'.join(names) or '1'}")
    return " + ".join(parts)
