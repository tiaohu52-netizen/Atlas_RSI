"""Generate falsifiable input hypotheses and compare their forecasts at an unmeasured point."""

from itertools import combinations, islice
import math

from .active import error, indices, interpolate, magnitude, predict


def _localized(observed, coefficients, axes, tolerance):
    supports = set()
    for term in sorted(coefficients, key=lambda m: (-magnitude(coefficients[m]), m)):
        if term.bit_count() < 2 or magnitude(coefficients[term]) <= tolerance:
            continue
        for bit in indices(term):
            child = term ^ (1 << bit)
            if child in observed or child in supports:
                continue
            assumed = tuple(x + y for x, y in zip(predict(coefficients, child), coefficients[term]))
            fit = interpolate({**observed, child: assumed})
            supports.add(child)
            yield "effect on " + ", ".join(axes[i] for i in indices(child)), lambda mask, f=fit: predict(f, mask)


def _swap(mask, a, b):
    return mask ^ ((1 << a) | (1 << b)) if ((mask >> a) ^ (mask >> b)) & 1 else mask


def _symmetries(observed, axes, tolerance):
    for a, b in combinations(range(len(axes)), 2):
        mirrored = {_swap(m, a, b): y for m, y in observed.items()}
        if mirrored.keys() <= observed.keys() or any(error(y, observed[m]) > tolerance for m, y in mirrored.items()
                                                       if m in observed):
            continue
        fit = interpolate({**mirrored, **observed})
        def symmetric(mask, coeff=fit, i=a, j=b):
            return tuple(.5*x + .5*y for x, y in zip(predict(coeff, mask), predict(coeff, _swap(mask, i, j))))
        yield f"exchange {axes[a]} and {axes[b]}", symmetric


def _refit_low_order(observed, coefficients, axes, tolerance):
    """Rivals that re-attribute every measurement to bounded-degree terms."""
    import numpy as np

    masks = sorted(observed)
    for order, label in ((1, "additive refit (order <= 1)"), (2, "pairwise refit (order <= 2)")):
        basis = [m for m in range(1 << len(axes)) if m.bit_count() <= order]
        design = np.array([[1. if sub & m == sub else 0. for sub in basis] for m in masks])
        response = np.array([observed[m] for m in masks])
        solution = np.linalg.lstsq(design, response, rcond=None)[0]
        fit = {m: tuple(map(float, row)) for m, row in zip(basis, solution)}
        # Multilinear coefficients are unique on the cube, so differing
        # dictionaries necessarily predict differently somewhere. Only offer
        # real rivals; an identical completion separates nothing.
        zero = (0.,) * len(observed[masks[0]])
        if any(error(fit.get(m, zero), coefficients.get(m, zero)) > tolerance
               for m in set(fit) | set(coefficients)):
            yield label, lambda mask, f=fit: predict(f, mask)


def _gate_variants(observed, coefficients, axes, tolerance):
    """Rivals that read an interaction as an OR-gate or an XOR-gate."""
    outputs = len(next(iter(coefficients.values()), (0.,)))
    zero = (0.,) * outputs
    for term in sorted(coefficients):
        coefficient = coefficients[term]
        size = term.bit_count()
        if size < 2 or magnitude(coefficient) <= tolerance:
            continue
        members = list(indices(term))
        # OR: the witnessed effect already fires when any single member is
        # present. Inclusion-exclusion moves the term onto its subsets so
        # the union of members still contributes the coefficient exactly once.
        or_fit = dict(coefficients)
        for combo in range(1, (1 << size) - 1):
            sub = sum(1 << members[i] for i in range(size) if (combo >> i) & 1)
            sign = 1. if combo.bit_count() % 2 else -1.
            base = or_fit.get(sub, zero)
            or_fit[sub] = tuple(b + sign * c for b, c in zip(base, coefficient))
        if size % 2 == 0:
            base = or_fit.get(term, zero)
            or_fit[term] = tuple(b - 2 * c for b, c in zip(base, coefficient))
        yield ("disjunctive gate (" + " | ".join(axes[i] for i in members) + ")",
               lambda mask, f=or_fit: predict(f, mask))
        if size == 2:
            a, b = (1 << members[0], 1 << members[1])
            xor_fit = dict(coefficients)
            for sub, weight in ((a, 1.), (b, 1.), (term, -3.)):
                base = xor_fit.get(sub, zero)
                xor_fit[sub] = tuple(x + weight * c for x, c in zip(base, coefficient))
            yield ("exclusive gate (" + axes[members[0]] + " ^ " + axes[members[1]] + ")",
                   lambda mask, f=xor_fit: predict(f, mask))


def _external(method, axes, observed):
    examples = tuple((tuple(axes[i] for i in indices(mask)), vector) for mask, vector in observed.items())
    for name, predictor in method(axes, examples):
        yield str(name), lambda mask, f=predictor: tuple(map(float, f(tuple(axes[i] for i in indices(mask)))))


def discriminate(observed, coefficients, pool, tolerance, limit, axes, methods, errors):
    def record(label, exc):
        issue = {"method": label, "error": f"{type(exc).__name__}: {exc}"}
        if issue not in errors:
            errors.append(issue)
    def checked(fn, mask):
        y = tuple(map(float, fn(mask)))
        if len(y) != len(observed[0]) or not all(map(math.isfinite, y)):
            raise ValueError("invalid hypothesis output")
        return y
    streams = [("localization", _localized(observed, coefficients, axes, tolerance)),
               ("symmetry", _symmetries(observed, axes, tolerance)),
               ("low_order_refit", _refit_low_order(observed, coefficients, axes, tolerance)),
               ("gate_variants", _gate_variants(observed, coefficients, axes, tolerance))]
    streams.extend((getattr(method, "__name__", type(method).__name__), _external(method, axes, observed))
                   for method in methods)
    rivals = [("current specimen", lambda mask: predict(coefficients, mask))]
    # Give each source an opportunity to propose an explanation; a generator
    # producing inconsistent proposals cannot consume the full planning loop.
    streams = [(name, iter(islice(stream, limit))) for name, stream in streams]
    while streams and len(rivals) <= limit:
        for label, stream in streams[:]:
            try:
                candidate = next(stream, None)
            except Exception as exc:
                record(label, exc)
                candidate = None
            if candidate is None:
                streams.remove((label, stream))
                continue
            try:
                name, fn = candidate
                if all(error(checked(fn, m), value) <= tolerance for m, value in observed.items()):
                    rivals.append((name, fn))
            except Exception as exc:
                record(label, exc)
            if len(rivals) > limit:
                break
    if len(rivals) == 1:
        return None
    rows = []
    for name, fn in rivals:
        try:
            rows.append((name, [checked(fn, mask) for mask in pool]))
        except Exception as exc:
            record(name, exc)
    if len(rows) < 2:
        return None
    best = None
    for mask, values in zip(pool, zip(*(v for _, v in rows))):
        spread = max(max(col) - min(col) for col in zip(*values, strict=True))
        key = spread, -mask.bit_count(), -mask
        if best is None or key > best[0]:
            best = key, mask, values
    if best is None or best[0][0] <= tolerance:
        return None
    key, mask, values = best
    return mask, dict(reason="disagreement", alternatives=len(rows), predicted_spread=key[0],
                      forecasts=[dict(hypothesis=name, value=list(v)) for (name, _), v in zip(rows, values)])
