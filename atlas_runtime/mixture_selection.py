"""Choose among measured actions under a hard budget and uncertain source proportions.

For a feasible candidate a with source losses L[a], its empirical worst regret is
max_b max_p p·(L[a] - L[b]). The competitor b has the same budget; p belongs to
the reported intersection of the simplex with the source intervals. This is the
finite-action version of the minimax-regret objective in Agarwal and Zhang (2022).
"""
from fractions import Fraction
import math


def _number(value, label):
    """Use the written decimal or rational value, preserving integer byte counts."""
    if isinstance(value, bool) or not isinstance(value, (str, int, float, Fraction)):
        raise ValueError(f"{label} must be a finite number")
    try:
        return Fraction(str(value))
    except (ValueError, ZeroDivisionError) as err:
        raise ValueError(f"{label} must be a finite number") from err


def _json_number(value):
    if value.denominator == 1:
        return value.numerator
    try:
        result = float(value)
    except OverflowError:
        return str(value)
    # Preserve a nonzero result whose magnitude is below binary64's range.
    return result if result else str(value)


def _labels(table, label):
    if not isinstance(table, dict) or not table or any(not isinstance(k, str) or not k for k in table):
        raise ValueError(f"{label} requires a nonempty mapping with string identifiers")
    return sorted(table)


def _loss_table(raw):
    candidates = _labels(raw, "losses")
    first = raw[candidates[0]]
    sources = _labels(first, "source losses")
    units = {s: _labels(first[s], f"paired units for {s!r}") if isinstance(first[s], dict) else None
             for s in sources}
    losses = {}
    for name in candidates:
        row = raw[name]
        if not isinstance(row, dict) or row.keys() != first.keys():
            raise ValueError(f"candidate {name!r} has a different set of sources")
        values = []
        for s in sources:
            cell = row[s]
            label = f"loss for {name!r} on {s!r}"
            if units[s] is None:
                values.append(_number(cell, label))
            else:
                if not isinstance(cell, dict) or cell.keys() != first[s].keys():
                    raise ValueError(f"{label} has a different set of paired units")
                values.append(sum(_number(v, label) for v in cell.values()) / len(cell))
        losses[name] = values
    return losses, sources, units


def _nominal(raw, sources):
    if raw is None:
        return [Fraction(1, len(sources)) for _ in sources]
    if not isinstance(raw, dict) or set(raw) != set(sources):
        raise ValueError("nominal proportions must cover the measured sources")
    weights = [_number(raw[s], f"nominal proportion for {s!r}") for s in sources]
    total = sum(weights)
    # A list of correctly rounded binary64 proportions need not sum to exactly one.
    rounding = Fraction(math.ulp(1.0)) if any(isinstance(v, float) for v in raw.values()) else 0
    if min(weights) < 0 or max(weights) > 1 or abs(total - 1) > rounding:
        raise ValueError("nominal proportions must be probabilities summing to one")
    return [w / total for w in weights]


def _bounds(raw, sources):
    if not isinstance(raw, dict) or raw.keys() - set(sources):
        raise ValueError("bounds may only name measured sources")
    lower, upper = [], []
    for s in sources:
        pair = raw.get(s, (0, 1))
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError(f"expected [lower, upper] for {s!r}")
        a, b = (_number(v, f"bound for {s!r}") for v in pair)
        if min(a, b) < 0 or max(a, b) > 1:
            raise ValueError(f"bounds for {s!r} must be proportions in [0, 1]")
        lower.append(a)
        upper.append(b)
    return lower, upper


def _dot(x, y):
    return sum(a*b for a, b in zip(x, y, strict=True))


def _maximize(coefficients, lower, upper):
    """Attain the linear maximum by filling remaining mass in descending coefficient order."""
    weights = lower.copy()
    remaining = 1 - sum(lower)
    for i in sorted(range(len(weights)), key=coefficients.__getitem__, reverse=True):
        if not remaining:
            break
        extra = min(remaining, upper[i] - weights[i])
        weights[i] += extra
        remaining -= extra
    return _dot(weights, coefficients), weights


def _worst(row, losses, lower, upper, pointwise):
    if pointwise is not None:
        # With the whole simplex, a pure source attains the maximum. O(actions * sources) overall.
        gaps = [value - minimum for value, (minimum, _) in zip(row, pointwise, strict=True)]
        i = max(range(len(row)), key=gaps.__getitem__)
        vertex = [Fraction(int(j == i)) for j in range(len(row))]
        return gaps[i], pointwise[i][1], vertex
    worst = None
    for rival, other in losses.items():
        differences = [a-b for a, b in zip(row, other, strict=True)]
        gap, mixture = _maximize(differences, lower, upper)
        if worst is None or gap > worst[0]:
            worst = gap, rival, mixture
    return worst


def select(request):
    """Input is losses[action][source], optional costs, budget, nominal and bounds.

    Each cell may also map paired unit IDs to losses, averaged within that source.
    Numeric totals and comparisons use exact ratios of the supplied JSON decimals.
    Bounds may use strings such as '1/3' for exact nonterminating endpoints.
    Nominal proportions describe the calibration baseline, independently of bounds.
    Nonintegral values outside the binary64 output range are returned as rational text.
    """
    losses, sources, units = _loss_table(request["losses"])
    nominal = _nominal(request.get("nominal"), sources)
    lower, upper = _bounds(request.get("bounds", {}), sources)
    budget = _number(request["budget"], "budget") if request.get("budget") is not None else None
    raw_costs = request.get("costs")
    if raw_costs is None:
        if budget is not None:
            raise ValueError("a budget requires a measured cost for every candidate")
        costs = {}
    else:
        if not isinstance(raw_costs, dict) or raw_costs.keys() != losses.keys():
            raise ValueError("costs must cover exactly the measured candidates")
        costs = {a: _number(v, f"cost for {a!r}") for a, v in raw_costs.items()}
    if any(c < 0 for c in costs.values()) or (budget is not None and budget < 0):
        raise ValueError("costs and budget must be nonnegative")
    eligible = {a: row for a, row in losses.items() if budget is None or costs[a] <= budget}
    report = dict(
        source_bounds={s: [_json_number(lo), _json_number(hi)] for s, lo, hi in zip(sources, lower, upper)},
        nominal_mixture={s: _json_number(p) for s, p in zip(sources, nominal)},
        source_unit_counts={s: (len(ids) if ids is not None else None) for s, ids in units.items()},
        budget=_json_number(budget) if budget is not None else None,
        costs={a: _json_number(c) for a, c in costs.items()},
        eligible_candidates=list(eligible),
    )
    if any(a > b for a, b in zip(lower, upper)) or sum(lower) > 1 or sum(upper) < 1:
        return dict(report, status="infeasible_mixture", lower_mass=str(sum(lower)), upper_mass=str(sum(upper)))
    if not eligible:
        return dict(report, status="infeasible_budget")
    pointwise = None
    if not any(lower) and all(p == 1 for p in upper):
        pointwise = [min((row[i], a) for a, row in eligible.items()) for i in range(len(sources))]
    scores, nominal_losses, worst_regrets = {}, {}, {}
    for name, row in eligible.items():
        nominal_losses[name] = _dot(nominal, row)
        gap, rival, mass = _worst(row, eligible, lower, upper, pointwise)
        worst_regrets[name] = gap
        witness = dict(mixture={s: _json_number(p) for s, p in zip(sources, mass)},
                       competitor=rival, selected_loss=_json_number(_dot(row, mass)),
                       competitor_loss=_json_number(_dot(eligible[rival], mass)))
        if request.get("exact"):
            witness.update(exact_mixture=dict(zip(sources, map(str, mass))), exact_regret=str(gap))
        scores[name] = dict(candidate=name, nominal_loss=_json_number(nominal_losses[name]),
                            worst_regret=_json_number(gap), witness=witness)

    if costs:
        def nominal_key(a):
            return nominal_losses[a], costs[a], a
    else:
        def nominal_key(a):
            return nominal_losses[a], a

    mean_choice = min(eligible, key=nominal_key)
    robust_choice = min(eligible, key=lambda a: (worst_regrets[a], nominal_key(a)))
    report.update(status="selected", nominal=scores[mean_choice], robust=scores[robust_choice], candidates=scores)
    randomized = request.get("randomized", False)
    if randomized is not False:
        if randomized is not True and not isinstance(randomized, dict):
            raise ValueError("randomized must be a boolean or an options mapping")
        from .mixture_selection_randomized import solve
        report["randomized"] = solve(eligible, sources, lower, upper, pointwise, robust_choice, costs,
                                     {} if randomized is True else randomized)
    return report
