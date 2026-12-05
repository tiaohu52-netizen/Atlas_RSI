"""Counterexample-guided identification on a finite set of independently switchable inputs."""

from dataclasses import dataclass, field
import math
import random
from itertools import combinations

FORMAT = "atlas-multilinear-specimen-v1"
NEWTON_FORMAT = "atlas-newton-specimen-v1"
NUMERIC_FORMAT = "atlas-polynomial-specimen-v1"


class InputsUnavailable(NotImplementedError):
    """A callable model has no declared examples for its forward arguments."""


@dataclass
class Surface:
    """Observe named switches; optional fractional levels must have a physical meaning."""
    axes: tuple
    observe: object
    reference: dict
    readout: dict = field(default_factory=dict)
    forward_calls: object = None
    continuous: tuple = ()
    observe_levels: object = None
    frame: str = ""
    coordinate_ids: dict = field(default_factory=dict)
    total_axes: int | None = None
    input_key: object = None
    alternative: object = None


def predict(coefficients, mask):
    active = [v for term, v in coefficients.items() if term & mask == term]
    return tuple(map(math.fsum, zip(*active)))


def interpolate(observed):
    """Triangular interpolation. On a complete subcube these are its mixed finite differences."""
    coefficients = {}
    for mask in sorted(observed, key=lambda m: (m.bit_count(), m)):
        value = observed[mask]
        previous = predict(coefficients, mask) if coefficients else (0.,) * len(value)
        delta = tuple(y - p for y, p in zip(value, previous))
        if not all(map(math.isfinite, delta)):
            raise ArithmeticError("finite differences exceed the working numeric range")
        coefficients[mask] = delta
    return coefficients


def indices(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def magnitude(vector):
    """The infinity norm of a readout vector.

    An empty vector has no magnitude: there is nothing to measure, so the answer is
    unknown -- not zero. A silent zero here would turn "nothing was read" into "the
    prediction was perfect".
    """
    values = list(map(abs, vector))
    if not values:
        raise ValueError("magnitude of an empty readout vector is unknown, not zero")
    return max(values)


def error(left, right):
    if len(left) != len(right):
        raise ValueError("readout dimensions changed between observations")
    difference = magnitude(x - y for x, y in zip(left, right))
    if not math.isfinite(difference):
        raise ValueError("absolute prediction error exceeds the working numeric range")
    return difference


def candidate_masks(n, used, rng, limit):
    size = 1 << n
    if size <= limit:
        return sorted(set(range(size)) - used)
    full = size - 1
    pool = set()
    for i in range(n):
        bit = 1 << i
        pool.update((bit, full ^ bit))
    pool.update(rng.randrange(size) for _ in range(limit))
    remaining = sorted(pool - used)
    if not remaining and len(used) < size:
        # Among the first len(used)+1 masks there must be an unseen one.
        return [next(m for m in range(len(used) + 1) if m not in used)]
    return remaining


def _corners(surface, trials, *, seed, tolerance, hints, max_axes, hypotheses, held,
             strategy="disagree", seeded=None, chain=None):
    from .commitment import Chain
    from .hypotheses import discriminate
    if strategy not in ("disagree", "shuffle", "sequential"):
        raise ValueError(f"unknown selection strategy: {strategy!r}")
    if chain is None:
        chain = Chain()
    axes = tuple(surface.axes)
    if len(set(axes)) != len(axes) or any(not isinstance(x, str) or not x for x in axes):
        raise ValueError("experiment axes need distinct names")
    if type(trials) is not int or trials < 0 or not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("invalid observation budget or absolute tolerance")
    rng = random.Random(seed)
    keep = max(1, trials.bit_length()) if max_axes is None else max_axes
    if type(keep) is not int or keep < 1:
        raise ValueError("max_axes must be a positive integer")
    if len(axes) > keep:
        axes = tuple(axes[i] for i in sorted(rng.sample(range(len(axes)), keep)))
    n = len(axes)
    full = (1 << n) - 1
    measured, failed = dict(seeded or ()), set()
    rounds = []
    replay_ok = False
    after_change = None
    proposal_errors = []
    numeric_problem = None
    if not n:
        hints = ()
    transfer = {}
    for hint in hints:
        if len(hint["axes"]) < 2 or not set(hint["axes"]) <= set(axes):
            continue
        positions = sorted(axes.index(a) for a in hint["axes"])
        joint = sum(1 << i for i in positions)
        transfer[joint] = hint
        # A transferred interaction can be tested by its entire subcube.
        # Leave room for independent exploration on the current object.
        if 1 << len(positions) <= max(4, trials // 2):
            for degree in range(1, len(positions)):
                for subset in combinations(positions, degree):
                    transfer[sum(1 << i for i in subset)] = hint
        break
    def names(mask):
        return [axes[i] for i in indices(mask)]
    for m in sorted(seeded or ()):
        row = dict(changed=names(m), reason="axis_screening", observed=list(measured[m]))
        chain.commit(row)
        rounds.append(row)
    for _ in range(trials):
        try:
            coefficients = interpolate(measured)
        except (ArithmeticError, ValueError) as exc:
            numeric_problem = str(exc)
            break
        used = set(measured) | failed | held
        design = {}
        if not measured:
            mask, reason = 0, "reference"
        elif not replay_ok:
            mask, reason = 0, "repeat_reference"
        elif after_change is None and any(measured):
            mask, reason = 0, "return_to_reference"
        elif len(used) == 1 << n:
            break
        elif strategy != "disagree":
            # Ablation arms: pick among unused masks without the disagreement rule.
            remaining = sorted(set(range(1 << n)) - used)
            mask = rng.choice(remaining) if strategy == "shuffle" else remaining[0]
            design = {}
            reason = strategy
        else:
            prediction = None
            for proposed, hint in transfer.items():
                if proposed not in used:
                    prediction = proposed, dict(reason="previous_counterexample", source=hint["source"],
                                                hypothesis=hint["axes"])
                    break
            if prediction is None and full not in used:
                prediction = full, dict(reason="joint_change")
            if prediction is None:
                pool = candidate_masks(n, used, rng, max(32, 4 * n))
                children = {m ^ (1 << i) for m, v in coefficients.items() if magnitude(v) > tolerance
                            for i in indices(m)}
                pool = sorted(set(pool) | (children - used))
                prediction = discriminate(measured, coefficients, pool, tolerance, min(12, len(pool)),
                                          axes, hypotheses, proposal_errors)
                if prediction is None:
                    # With no separating forecast, cover a distant unmeasured combination.
                    choice = max(pool, key=lambda m: (min((m ^ seen).bit_count() for seen in used), -m.bit_count(), -m))
                    prediction = choice, dict(reason="coverage")
            mask, design = prediction
            reason = design.pop("reason")
        forecast = predict(coefficients, mask) if coefficients else None
        row = dict(changed=names(mask), reason=reason, **design)
        if forecast is not None:
            row["prediction"] = list(forecast)
        chain.commit(row)
        rounds.append(row)
        try:
            values = tuple(float(x) for x in surface.observe(row["changed"]))
            if not values or not all(map(math.isfinite, values)):
                raise ValueError("observation has no finite numeric vector")
            if forecast is not None:
                row["max_abs_error"] = error(values, forecast)
            for rival in row.get("forecasts", ()):
                rival["max_abs_error"] = error(values, rival["value"])
            row["observed"] = list(values)
        except (OSError, RuntimeError, AttributeError, IndexError, TypeError, ValueError) as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
            failed.add(mask)
            if mask == 0:
                replay_ok = False
                if reason == "return_to_reference":
                    after_change = False
                break
            continue
        if reason in ("repeat_reference", "return_to_reference"):
            replay_ok = row["max_abs_error"] <= tolerance
            if reason == "return_to_reference":
                after_change = replay_ok
            if not replay_ok:
                break
        else:
            measured[mask] = values
    report = dict(axes=list(axes), available_axes=getattr(surface, "total_axes", None) or len(surface.axes),
                  trials=rounds, seed=seed,
                  tolerance=tolerance, observed_inputs=len(measured), possible_inputs=1 << n,
                  reference_reproduced=replay_ok, reference_after_change=after_change,
                  exhaustive=replay_ok and len(measured) == 1 << n and (not n or after_change is True))
    if proposal_errors:
        report["hypothesis_errors"] = proposal_errors
    try:
        coefficients = interpolate(measured)
    except (ArithmeticError, ValueError) as exc:
        numeric_problem = str(exc)
    if numeric_problem:
        report["limitation"] = numeric_problem
        return report
    if not replay_ok:
        report["limitation"] = (rounds[-1].get("error") if rounds else None) or (
            "repeated reference changed; a reset or a stochastic measurement is needed"
            if len(rounds) > 1 else "two successful reference observations are needed")
        return report
    terms = []
    for mask, vector in coefficients.items():
        if mask and not any(vector):
            continue
        complete = sum(1 for s in measured if s & mask == s) == (1 << mask.bit_count())
        terms.append(dict(axes=names(mask), coefficient=list(vector), subcube_measured=complete))
    report["specimen"] = dict(format=FORMAT, axes=list(axes), terms=terms,
                              readout=surface.readout, reference=surface.reference)
    if transfer:
        joint, hint = next(iter(transfer.items()))
        components = {s for s in measured if s & joint == s}
        if len(components) == 1 << joint.bit_count():
            contributing = [i for i, row in enumerate(rounds, 1) if "observed" in row
                            and set(row["changed"]) <= set(hint["axes"])
                            and row["reason"] not in ("repeat_reference", "return_to_reference")]
            change = interpolate({s: measured[s] for s in components})[joint]
            report["tested_hint"] = dict(axes=hint["axes"], source=hint["source"], coefficient=list(change),
                                         present=magnitude(change) > tolerance, verified_at=max(contributing))
    return report


def research(surface, trials, *, seed=0, tolerance=1e-6, hints=(), max_axes=None,
             hypotheses=(), strategy="disagree", screen_axes=None):
    from .commitment import Chain
    if type(trials) is not int or trials < 0:
        raise ValueError("trials must be a nonnegative integer")
    axis_limit = max(1, trials.bit_length()) if max_axes is None else max_axes
    if type(axis_limit) is not int or axis_limit < 1:
        raise ValueError("max_axes must be positive")
    names = tuple(surface.axes)
    screening = None
    seeded = None
    screened_calls = 0
    if len(names) > axis_limit:
        if screen_axes:
            from .screening import screen
            original_axes = len(names)
            kept, screening, seeded = screen(surface, axis_limit, max(0, trials - 3), tolerance)
            screened_calls = len(screening["queries"])
            names = kept
            surface = Surface(names, surface.observe, surface.reference, surface.readout,
                              surface.forward_calls,
                              tuple(a for a in surface.continuous if a in names),
                              surface.observe_levels, surface.frame, surface.coordinate_ids,
                              original_axes, surface.input_key)
        else:
            names = tuple(names[i] for i in sorted(random.Random(seed).sample(range(len(names)), axis_limit)))
    graded = callable(getattr(surface, "observe_levels", None)) and bool(set(surface.continuous).intersection(names))
    reserve = trials // 3 if graded and trials >= 6 else 0
    domain = 1 << len(names)
    held = set()
    if not graded and trials >= 5 and trials < domain + 2:
        rng = random.Random(f"corner audit {seed}")
        available = sorted(set(range(1, domain - 1)) - set(seeded or ()))
        while len(held) < min(4, trials // 5, domain - 2) and available:
            held.add(available.pop(rng.randrange(len(available))))
        reserve = len(held)
    chain = Chain()
    result = _corners(surface, trials - reserve - screened_calls, seed=seed, tolerance=tolerance,
                      hints=hints, max_axes=axis_limit, hypotheses=hypotheses, held=held,
                      strategy=strategy, seeded=seeded, chain=chain)
    if screening is not None:
        result["axis_screening"] = screening
    result["all_corners_measured"] = result["observed_inputs"] == result["possible_inputs"]
    if graded and set(surface.continuous).intersection(result["axes"]):
        result["exhaustive"] = False
    post_calls = sum(1 for row in result["trials"] if row.get("reason") != "axis_screening")
    left = trials - screened_calls - post_calls
    if "specimen" in result and graded:
        from .numeric import refine

        refine(surface, result, left, tolerance, seed, chain=chain)
    elif "specimen" in result and held:
        coefficients = {sum(1 << names.index(a) for a in t["axes"]): t["coefficient"]
                        for t in result["specimen"]["terms"]}
        audit = []
        for mask in sorted(held):
            changed = [names[i] for i in indices(mask)]
            expected = predict(coefficients, mask)
            row = dict(changed=changed, prediction=list(expected), reason="frozen_prediction")
            chain.commit(row)
            audit.append(row)
            try:
                values = tuple(map(float, surface.observe(changed)))
                if not all(map(math.isfinite, values)):
                    raise ValueError("nonfinite audit observation")
                row.update(observed=list(values), max_abs_error=error(expected, values))
            except (OSError, RuntimeError, ValueError, TypeError, IndexError, KeyError, AttributeError) as exc:
                row["error"] = str(exc)
        result["audit"] = audit_result(audit, tolerance)
    elif (not result["reference_reproduced"] and len(result["trials"]) >= 2
          and "observed" in result["trials"][-1]):
        # A changing reference is itself observable. Compare two chronological
        # forecasts at fixed input, without interpreting a time trend as an input effect.
        history = [tuple(r["observed"]) for r in result["trials"] if not r["changed"] and "observed" in r]
        comparisons = []
        for _ in range(left):
            last, prior = history[-1], history[-2]
            trend = [a + (a-b) for a, b in zip(last, prior)]
            row = dict(previous_value=list(last), linear_trend=trend)
            chain.commit(row)
            comparisons.append(row)
            try:
                y = tuple(map(float, surface.observe([])))
                if len(y) != len(last) or not all(map(math.isfinite, y)):
                    raise ValueError("reference readout changed shape or became nonfinite")
                row.update(observed=list(y), previous_error=error(y, last), trend_error=error(y, trend))
            except (OSError, RuntimeError, TypeError, ValueError, IndexError, KeyError, AttributeError) as exc:
                row["error"] = str(exc)
                break
            history.append(y)
        result["reference_trajectory"] = comparisons
    result["commit_chain"] = chain.report()
    return result


def audit_result(rows, tolerance):
    errors = [r["max_abs_error"] for r in rows if "max_abs_error" in r]
    return dict(trials=rows, within_tolerance=(all(e <= tolerance for e in errors)
                if len(errors) == len(rows) and errors else None),
                max_abs_error=max(errors) if errors else None)
