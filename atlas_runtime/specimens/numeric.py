"""Refine a model of numeric inputs and test its frozen predictions at fresh points."""

import math
import random

from .active import NUMERIC_FORMAT, audit_result, interpolate


def node(order):
    if order <= 1:
        return float(order)
    k = order - 1
    scale = 1 << k.bit_length()
    return (2 * (k - scale // 2) + 1) / scale


def basis(order, x):
    if order == 0:
        return 1.
    if order == 1:
        return x
    at = node(order)
    value = 1.
    for j in range(order):
        previous = node(j)
        if x == previous:
            return 0.
        value *= (x - previous) / (at - previous)
    return value


def anchored_chebyshev(order, x):
    if order < 2:
        return 1. if order == 0 else x
    # |T_k| <= 1 on [-1,1]; multiplying by 4x(1-x) preserves both measured endpoints.
    return 4*x*(1-x)*math.cos((order-2) * math.acos(2*x-1))


def evaluate(terms, point, outputs, basis_fn=basis):
    products = [[] for _ in range(outputs)]
    for powers, coefficient in terms.items():
        weight = math.prod(basis_fn(order, point[i]) for i, order in enumerate(powers) if order)
        if weight:
            for column, c in zip(products, coefficient):
                column.append(weight * c)
    return tuple(map(math.fsum, products))


def _fit(corners, samples, outputs, tolerance):
    """Choose the lowest tested total degree that fits the measured residuals."""
    import numpy as np

    if not samples:
        return dict(corners)
    candidates = set(samples)
    for powers in samples:
        for i, order in enumerate(powers):
            if order:
                child = _at(powers, i, order-1)
                if max(child) >= 2:
                    candidates.add(child)
            if order >= 2:
                zeros = (0,) * len(powers)
                candidates.update(_at(zeros, i, k) for k in range(2, order+1))
    candidates = sorted(candidates, key=lambda q: (sum(q), q))
    points = [tuple(map(node, p)) for p in samples]
    response = np.asarray(list(samples.values())) - np.asarray([evaluate(corners, p, outputs) for p in points])
    if np.max(np.abs(response)) <= tolerance:
        return dict(corners)
    matrix = np.array([[math.prod(anchored_chebyshev(o, x) for o, x in zip(q, point) if o)
                        for q in candidates] for point in points])
    # Discard singular directions that would amplify floating-point noise.
    for i, term in enumerate(candidates, 1):
        if i < len(candidates) and sum(candidates[i]) == sum(term):
            continue
        design = matrix[:, :i]
        coefficients = np.linalg.lstsq(design, response, rcond=math.sqrt(np.finfo(float).eps))[0]
        if i == len(candidates) or np.max(np.abs(response - design @ coefficients)) <= tolerance:
            return {**corners, **{k: tuple(map(float, v)) for k, v in zip(candidates[:i], coefficients) if any(v)}}


def _at(powers, i, k):
    return powers[:i] + (k,) + powers[i+1:]


def _propose(terms, tried, continuous, tolerance):
    zero = (0,) * len(next(iter(terms)))
    joint = tuple(2 if i in continuous else 0 for i in range(len(zero)))
    if joint not in tried:
        return joint, "joint_midpoint"
    for i in continuous:
        single = _at(zero, i, 2)
        if single not in tried:
            return single, "axis_midpoint"
    candidates = {}
    for parent, coef in terms.items():
        surplus = max(map(abs, coef))
        for i in range(len(parent)):
            orders = [max(0, parent[i]-1), parent[i]+1]
            for order in orders:
                if order > 1 and i not in continuous:
                    continue
                child = _at(parent, i, order)
                if child in tried or max(child) < 2:
                    continue
                # A large unexplained effect gives priority to its neighbors.
                priority = (int(max(parent) >= 2 and surplus > tolerance),
                            surplus / (1 + sum(child)), -sum(child))
                candidates[child] = max(candidates.get(child, priority), priority)
    if not candidates:
        # Keep looking for counterexamples even when the simplest surviving
        # model already fits. Extra measurements do not force extra terms.
        frontier = {_at(p, i, p[i]+1) for p in tried for i in continuous}
        unseen = frontier - tried
        return (min(unseen, key=lambda p: (sum(p), p)), "challenge_current_fit") if unseen else (None, "no_untried_neighbor")
    return max(sorted(candidates), key=candidates.get), "refine_measured_effect"


def refine(surface, result, remaining, tolerance, seed, chain=None):
    """Keep the final audit out of fitting and record every pre-observation prediction."""
    axes = tuple(result["axes"])
    continuous = tuple(i for i, name in enumerate(axes) if name in surface.continuous)
    if not continuous or remaining <= 0 or not result.get("reference_reproduced"):
        return
    observed = {sum(1 << axes.index(a) for a in row["changed"]): tuple(row["observed"])
                for row in result["trials"] if "observed" in row and row["reason"] not in ("repeat_reference", "return_to_reference")}
    outputs = len(observed[0])
    def orders(mask):
        return tuple(int(bool(mask & (1 << i))) for i in range(len(axes)))
    corners = {orders(m): v for m, v in interpolate(observed).items()}
    tried = set(corners)
    samples = {}
    key_fn = getattr(surface, "input_key", None)
    def input_key(point):
        return key_fn(dict(zip(axes, point))) if callable(key_fn) else point
    occupied = {input_key(tuple(map(node, powers))) for powers in tried}
    rng = random.Random(seed)
    # Draw the audit positions before reading any interior responses. Binary
    # coordinates stay on their original support.
    audit_size = min(4, max(1, remaining // 3)) if remaining >= 2 else 0
    audit_points = []
    for _ in range(16 * audit_size):
        point = tuple(rng.uniform(.1, .9) if i in continuous else float(rng.getrandbits(1))
                      for i in range(len(axes)))
        key = input_key(point)
        if key not in occupied:
            occupied.add(key)
            audit_points.append(point)
            if len(audit_points) == audit_size:
                break
    records, audit = [], []
    def measure(point, coefficients, reason, dest):
        prediction = evaluate(coefficients, point, outputs, anchored_chebyshev)
        row = dict(levels=list(point), reason=reason, prediction=list(prediction))
        if chain is not None:
            chain.commit(row)
        dest.append(row)
        try:
            value = tuple(map(float, surface.observe_levels(dict(zip(axes, point)))))
            if len(value) != outputs or not all(map(math.isfinite, value)):
                raise ValueError("output no longer has the measured dimensions and finite values")
            row.update(observed=list(value), max_abs_error=max(abs(p-v) for p, v in zip(prediction, value)))
            return value
        except (OSError, RuntimeError, TypeError, ValueError, IndexError, KeyError, AttributeError) as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
            return None
    terms = dict(corners)
    planning = 0
    while len(records) < remaining - len(audit_points) and planning < max(32, remaining * 8):
        planning += 1
        selection, reason = _propose(terms, tried, continuous, tolerance)
        if selection is None:
            break
        tried.add(selection)
        point = tuple(map(node, selection))
        key = input_key(point)
        if key in occupied:
            continue
        occupied.add(key)
        value = measure(point, terms, reason, records)
        if value is not None:
            samples[selection] = value
            if records[-1]["max_abs_error"] > tolerance:
                terms = _fit(corners, samples, outputs, tolerance)
                records[-1]["revised"] = True
    final = terms
    for point in audit_points:
        measure(point, final, "frozen_prediction", audit)
    result["interior_trials"] = records
    result["audit"] = audit_result(audit, tolerance)
    result["audit"]["distinct_inputs"] = "materialized inputs" if callable(key_fn) else "declared coordinates"
    if len(audit_points) < audit_size:
        result["audit"]["sampling_note"] = "fewer distinct held-out inputs were available within the sampling budget"
    specimen = result["specimen"]
    specimen["format"] = NUMERIC_FORMAT
    specimen["basis"] = "endpoint_chebyshev"
    specimen["continuous_axes"] = [axes[i] for i in continuous]
    specimen["refinements"] = [dict(orders={axes[i]: order for i, order in enumerate(powers) if order},
                                    coefficient=list(vector))
                               for powers, vector in final.items() if max(powers) >= 2 and any(vector)]
