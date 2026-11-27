"""Exact query/key coordinate equivalence for supplied relative-position bilinear forms."""
from itertools import islice, product

import numpy as np

from .linear_equivalence import _reduce, number, wire


def inverse(matrix):
    n = len(matrix)
    augmented = np.concatenate([matrix.copy(), np.eye(n, dtype=int).astype(object)], axis=1)
    for j in range(n):
        pivot = next((i for i in range(j, n) if augmented[i, j]), None)
        if pivot is None:
            return None
        augmented[[j, pivot]] = augmented[[pivot, j]]
        augmented[j] = augmented[j] / augmented[j, j]
        for i in range(n):
            if i != j and augmented[i, j]:
                augmented[i] -= augmented[i, j] * augmented[j]
    return augmented[:, n:]


def _commutant_dimension(forms):
    # The unknown is X=A.T. Collect the coefficients of X B - B X = 0 in each entry.
    n = len(next(iter(forms.values())))
    pivots = {}
    for b in forms.values():
        for i, j in product(range(n), repeat=2):
            row = {}
            for k in range(n):
                u, v = i*n+k, k*n+j
                row[u] = row.get(u, 0) + b[k, j]
                row[v] = row.get(v, 0) - b[i, k]
            residual = _reduce({k: x for k, x in row.items() if x}, pivots)
            if residual:
                pivot = min(residual)
                pivots[pivot] = {k: x/residual[pivot] for k, x in residual.items()}
    return n*n - len(pivots)


def classify(req):
    forms = {key: np.array([[number(x) for x in row] for row in value], dtype=object)
             for key, value in req["forms"].items()}
    if not forms:
        raise ValueError("provide one or more exact relative-position forms")
    n = len(next(iter(forms.values())))
    if not n or any(b.shape != (n, n) for b in forms.values()):
        raise ValueError("relative-position forms must have the same positive square shape")
    entries = [number(x) for x in req["entries"]]
    if not entries or len(set(entries)) != len(entries):
        raise ValueError("provide distinct entries for the finite matrix family")
    budget = req["budget"]
    if type(budget) is not int or budget < 1:
        raise ValueError("provide a positive enumeration budget")
    observed = set(req.get("observed_forms", []))
    if not observed <= forms.keys():
        raise ValueError("observed forms must occur in the supplied form family")

    keys = [(name, i, j) for name in forms for i, j in product(range(n), repeat=2)]
    rejected = {key: set() for key in keys}
    examined = invertible = valid = limited = 0
    impostor = None
    for word in islice(product(entries, repeat=n*n), budget):
        examined += 1
        a = np.array(word, dtype=object).reshape(n, n)
        inv = inverse(a)
        if inv is None:
            continue
        index = invertible
        invertible += 1
        failures = []
        for name, b in forms.items():
            physical = a.T @ b @ inv.T
            if np.any(physical != b) != np.any(a.T @ b != b @ a.T):
                raise ArithmeticError("score and commutator disagree")
            for i, j in zip(*np.where(physical != b)):
                key = name, int(i), int(j)
                rejected[key].add(index)
                failures.append((key, b[i,j], physical[i,j]))
        if not failures:
            valid += 1
        if all(key[0] not in observed for key, _, _ in failures):
            limited += 1
            if failures and impostor is None:
                (name, i, j), reference, changed = failures[0]
                impostor = dict(matrix=[[wire(x) for x in row] for row in a],
                                observation=dict(form=name, query_basis=i, key_basis=j,
                                                 reference=wire(reference), changed=wire(changed)))

    # Each virtual matrix offers exact predictions for unasked probes. After each parent
    # score equality, remove hypotheses that predicted a different basis score and query again.
    remaining = set(range(invertible))
    rounds = []
    while len(remaining) > valid:
        key = max(keys, key=lambda k: len(remaining.intersection(rejected[k])))
        eliminated = remaining.intersection(rejected[key])
        if not eliminated:
            raise ArithmeticError("unresolved distinguishing observation")
        remaining.difference_update(eliminated)
        name, i, j = key
        rounds.append(dict(form=name, query_basis=i, key_basis=j, parent_score=wire(forms[name][i,j]),
                           excluded=len(eliminated), remaining=len(remaining)))
    size = len(entries)**(n*n)
    return dict(dimensions=n, family_size=size, examined=examined, exhaustive=examined == size,
                invertible=invertible, universal=valid, limited_panel_passes=limited,
                observed_forms=sorted(observed), commutant_dimension=_commutant_dimension(forms),
                counterexample=impostor, rounds=rounds)

