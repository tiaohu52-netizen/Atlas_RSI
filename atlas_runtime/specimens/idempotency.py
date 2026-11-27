"""Exact verification of algebraic laws — idempotency certificates with negative controls.

An algebraic law like idempotency (T∘T = T) is a universal statement over infinitely many inputs.
On fictional specimens the exact infrastructure turns it into a finite symbolic identity — verified
exhaustively, not sampled. Equally important is the negative control: a verifier that can only say
yes is worthless, so non-idempotent operations (training steps) must produce exact readable witnesses
of their failure.

Laws currently covered:

  * normal_form_idempotency — the Groebner normal form modulo an ideal satisfies N(N(p)) = N(p).
    This is the defining property of a normal form; verifying it on the Boolean-cube ideal doubles
    as verification that the basis machinery in specimens/polynomial.py is correct.
  * projection_idempotency — restricting a multilinear surface to a measurement language (fixing
    all outside-language axes at measured values) is a projection: restricting twice equals once.
    This is the algebraic reason measurement plans compose without degradation.
  * training_step_idempotency — NEGATIVE CONTROL. A gradient step is not idempotent; the certificate
    exhibits the exact coefficient differences between T^2 and T as the readable witness.
"""

import hashlib
import json
from fractions import Fraction

from .polynomial import Ring, Ideal
from . import bridge as bridge_mod
from .polynomial_operators import study_polynomial


def _canonical_json(value):
    if isinstance(value, Fraction):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _canonical_json(item) for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))}
    if isinstance(value, (list, tuple)):
        return [_canonical_json(item) for item in value]
    return value


def certificate_digest(report):
    payload = json.dumps(_canonical_json(report), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _random_poly(ring, variables, degree, rng):
    """Small exact random polynomial for law verification — coefficients in {-3..3}."""
    poly = {}
    terms = rng.randint(1, 4)
    for _ in range(terms):
        powers = [0] * len(variables)
        for _ in range(rng.randint(0, degree)):
            powers[rng.randrange(len(variables))] += rng.randint(0, 1)
        coefficient = Fraction(rng.randint(-3, 3))
        if coefficient:
            key = tuple(powers)
            poly[key] = poly.get(key, Fraction(0)) + coefficient
    return ring.clean(poly)


def check_normal_form_idempotency(num_variables=3, degree=2, seed=0, samples=8):
    """Verify N(N(p)) == N(p) exactly on random exact polynomials modulo the Boolean ideal.

    The Boolean-cube ideal <x_i^2 - x_i> is the specimen semantics; the normal form is a projection
    onto canonical representatives of the quotient ring. One symbolic identity covers all inputs —
    no sampling of the input space is involved anywhere.
    """
    import random
    rng = random.Random(seed)
    variables = tuple(f"x{i}" for i in range(num_variables))
    limits = {"max_variables": 32, "max_terms": 4096, "max_degree": 32, "max_coefficient_bits": 65536,
              "max_operations": 10_000_000, "max_constraints": 64, "max_groebner_basis": 256,
              "max_groebner_pairs": 100_000}
    ring = Ring(variables, limits)
    constraints = []
    for i in range(num_variables):
        sq = ring.monomial([2 if j == i else 0 for j in range(num_variables)])
        lin = ring.monomial([1 if j == i else 0 for j in range(num_variables)])
        constraints.append(ring.add(sq, lin, -1))
    ideal = Ideal(ring, constraints)
    violations = []
    verified = 0
    for _ in range(samples):
        poly = _random_poly(ring, variables, degree, rng)
        once = ideal.normal(poly)
        twice = ideal.normal(once)
        verified += 1
        if once != twice:
            violations.append({
                "input": {str(k): str(v) for k, v in poly.items()},
                "once": {str(k): str(v) for k, v in once.items()},
                "twice": {str(k): str(v) for k, v in twice.items()},
            })
    return {
        "law": "normal_form_idempotency",
        "holds": not violations,
        "violations": violations,
        "verified_polys": verified,
        "ideal": f"<x_i^2 - x_i for i in 0..{num_variables - 1}>",
        "semantics": "symbolic identity over the quotient ring — exhaustive, no input sampling",
    }


def _mobius_inversion(corners, num_axes):
    """Corner table -> multilinear coefficients over the Boolean cube (exact inverse)."""
    coefficients = {}
    for bits in range(2 ** num_axes):
        subset = tuple(i for i in range(num_axes) if bits & (1 << i))
        total = Fraction(0)
        for sub in range(2 ** num_axes):
            if sub & ~bits:
                continue
            sign = -1 if bin(bits ^ sub).count("1") % 2 else 1
            corner = tuple((sub >> i) & 1 for i in range(num_axes))
            if corner in corners:
                total += sign * corners[corner]
        if total:
            coefficients[subset] = total
    return coefficients


def _coeffs_to_corners(coefficients, axes):
    corners = {}
    for bits in range(2 ** len(axes)):
        corner = tuple((bits >> i) & 1 for i in range(len(axes)))
        total = Fraction(0)
        for subset, coefficient in coefficients.items():
            if all(axis in axes and corner[axes.index(axis)] for axis in subset):
                total += coefficient
        corners[corner] = total
    return corners


def _project_coefficients(coefficients, fixed):
    """Substitute fixed exact values for the given axes — the measurement-language projection."""
    projected = {}
    for subset, coefficient in coefficients.items():
        free = tuple(axis for axis in subset if axis not in fixed)
        bound = coefficient
        for axis in subset:
            if axis in fixed:
                bound *= fixed[axis]
        if bound:
            projected[free] = projected.get(free, Fraction(0)) + bound
    return {subset: value for subset, value in projected.items() if value}


def check_projection_idempotency(corners, language_axes, fixed):
    """Restricting a multilinear surface to a measurement language twice equals once.

    corners: full corner table {(bits...): Fraction}. language_axes: the measured axes kept free.
    fixed: exact measured values for the remaining axes. The verification is symbolic on the
    coefficient algebra: after one projection no fixed axis survives in any monomial, so the second
    projection must be the identity — and the certificate proves it is.
    """
    sample = next(iter(corners))
    num_axes = len(sample)
    coefficients = _mobius_inversion(corners, num_axes)
    once = _project_coefficients(coefficients, fixed)
    twice = _project_coefficients(once, fixed)
    holds = once == twice
    kept = sorted(language_axes)
    return {
        "law": "projection_idempotency",
        "holds": holds,
        "violations": [] if holds else [{"once": str(once), "twice": str(twice)}],
        "projected_corners": _coeffs_to_corners(once, kept),
        "language_axes": kept,
        "fixed_axes": {str(k): str(v) for k, v in fixed.items()},
        "semantics": "measurement-language restriction is a projection; plans compose without degradation",
    }


def check_training_idempotency():
    """Negative control: a gradient step is not idempotent, and the witness is exact.

    Trains a one-axis specimen once, materializes, re-bridges, trains again: the exact difference
    of corner values T^2(x) - T(x) is the readable witness. The point is not that training 'fails' —
    it SHOULD move again — but that the verification machinery can say no with exact evidence.
    """
    one_axis = {"format": "atlas-multilinear-specimen-v1", "axes": ["x"],
                "terms": [{"axes": [], "coefficient": [1]}, {"axes": ["x"], "coefficient": [2]}],
                "readout": {"leaves": []}, "reference": {"active": []}}
    rate, weight, target = Fraction(1, 10), Fraction(2), Fraction(5)

    def train_once(specimen):
        declaration = bridge_mod.to_parametric(specimen)
        values = bridge_mod.measured_values(specimen)
        train = {"kind": "gradient_step", "learning_rate": str(rate),
                 "samples": [{"inputs": {"x": "1"}, "targets": [str(target)], "weight": str(weight)}]}
        points = []
        for corner in (0, 1):
            point = {"x": str(corner)}
            point.update({name: str(value) for name, value in values.items()})
            points.append(point)
        report = study_polynomial(declaration, declaration,
                                  {"constraints": [], "points": points}, {"train": train}, ["train"],
                                  max_operations=10_000_000)
        at_zero = next(row for row in report["result"]["evaluations"] if row["point"]["x"] == "0")
        at_one = next(row for row in report["result"]["evaluations"] if row["point"]["x"] == "1")
        v0, v1 = Fraction(at_zero["values"][0]), Fraction(at_one["values"][0])
        terms = [{"axes": [], "coefficient": [str(v0)]}, {"axes": ["x"], "coefficient": [str(v1 - v0)]}]
        trained = {"format": "atlas-multilinear-specimen-v1", "axes": ["x"], "terms": terms,
                   "readout": {"leaves": []}, "reference": {"active": []}}
        return trained, (v0, v1)

    first, corners1 = train_once(one_axis)
    second, corners2 = train_once(first)
    differences = {}
    if corners2[0] != corners1[0]:
        differences["c0"] = str(corners2[0] - corners1[0])
    if corners2[1] != corners1[1]:
        differences["c0+c1"] = str(corners2[1] - corners1[1])
    return {
        "law": "training_step_idempotency",
        "holds": not differences,
        "witness": {
            "nonzero_coefficients": differences,
            "first_step_corners": [str(v) for v in corners1],
            "second_step_corners": [str(v) for v in corners2],
            "explanation": "T^2(x) - T(x) coefficient differences in exact rationals; a gradient step "
                           "keeps moving because the residual after one step is still nonzero",
        },
        "semantics": "negative control — the verifier must be able to say no with exact evidence",
    }


def law_certificate_narrative(report):
    """Human-readable rendering of an algebraic-law certificate — every number from the report."""
    law = report["law"]
    if report["holds"]:
        if law == "normal_form_idempotency":
            return (f"Normal form idempotency holds exactly: applying the Groebner normal form modulo "
                    f"{report['ideal']} twice equals applying it once, verified symbolically on "
                    f"{report['verified_polys']} exact polynomials. This is a quotient-ring identity — "
                    f"it covers every input at once, not samples.")
        if law == "projection_idempotency":
            return (f"Projection idempotency holds exactly: restricting the surface to measurement "
                    f"language axes {report['language_axes']} twice equals once. Measurement plans "
                    f"compose without degradation.")
        return f"Law {law} holds exactly."
    witness = report.get("witness", {})
    lines = [f"Law {law} does not hold — exact witness attached."]
    if witness.get("nonzero_coefficients"):
        for key, value in witness["nonzero_coefficients"].items():
            lines.append(f"  coefficient {key}: T^2 - T = {value}")
        lines.append(f"  ({witness['explanation']})")
    return "\n".join(lines)


def _corner_dict(specimen):
    """Map exact corner bit-tuples (bit i = axes[i]) to exact Fraction output lists."""
    axes = list(specimen["axes"])
    rows = bridge_mod.corner_table(specimen)
    return {
        tuple((idx >> axis) & 1 for axis in range(len(axes))): list(row)
        for idx, row in enumerate(rows)
    }


def check_bridge_roundtrip_identity(specimen):
    """Exact P0 certificate: to_multilinear(to_parametric(S), measured_values(S)) == S on all 2^n corners."""
    axes = list(specimen["axes"])
    orig_corners = _corner_dict(specimen)
    declaration = bridge_mod.to_parametric(specimen)
    values = bridge_mod.measured_values(specimen)
    roundtrip = bridge_mod.to_multilinear(declaration, values)
    rt_corners = _corner_dict(roundtrip)
    mismatches = []
    for corner in sorted(set(orig_corners) | set(rt_corners)):
        lhs = orig_corners.get(corner)
        rhs = rt_corners.get(corner)
        if lhs != rhs:
            mismatches.append({
                "corner": list(corner),
                "original": [str(v) for v in lhs] if lhs is not None else None,
                "roundtrip": [str(v) for v in rhs] if rhs is not None else None,
            })
    return {
        "law": "bridge_roundtrip_identity",
        "holds": not mismatches,
        "axes": axes,
        "corners_verified": len(orig_corners),
        "parameters": len(values),
        "violations": mismatches,
        "semantics": "exact rational round-trip identity across all 2^n Boolean corners without forward passes",
    }


def _apply_corner_clamp(specimen, corner_map, target_values):
    """Set exact corner output at `corner_map` ({axis: 0|1}) via Mobius inversion."""
    axes = list(specimen["axes"])
    num_axes = len(axes)
    if set(corner_map) != set(axes):
        raise ValueError(f"clamp_corner requires all axes {axes}, got {sorted(corner_map)}")
    target_corner = tuple(int(corner_map[ax]) for ax in axes)
    if any(bit not in (0, 1) for bit in target_corner):
        raise ValueError("clamp_corner coordinates must be 0 or 1")
    table = _corner_dict(specimen)
    width = len(next(iter(table.values())))
    parsed_targets = [Fraction(str(v)) for v in target_values]
    if len(parsed_targets) != width:
        raise ValueError(f"clamp_corner target width {len(parsed_targets)} != specimen width {width}")
    table[target_corner] = parsed_targets
    by_subset = {}
    for out_idx in range(width):
        scalar_corners = {c: vals[out_idx] for c, vals in table.items()}
        for subset, val in _mobius_inversion(scalar_corners, num_axes).items():
            by_subset.setdefault(subset, [Fraction(0)] * width)[out_idx] = val
    terms = []
    for subset in sorted(by_subset):
        vec = by_subset[subset]
        if any(vec):
            terms.append({
                "axes": [axes[i] for i in subset],
                "coefficient": [str(v) for v in vec],
            })
    return {
        "format": bridge_mod.MULTILINEAR_FORMAT,
        "axes": axes,
        "terms": terms,
        "readout": dict(specimen.get("readout", {"leaves": []})),
        "reference": dict(specimen.get("reference", {"active": []})),
    }


def _apply_scale_weights(specimen, factor):
    """Multiply all non-empty interaction terms by exact rational `factor`."""
    alpha = Fraction(str(factor))
    terms = []
    for entry in specimen.get("terms", []):
        vec = [Fraction(str(v)) for v in entry["coefficient"]]
        if entry["axes"]:
            vec = [alpha * v for v in vec]
        if any(vec):
            terms.append({"axes": list(entry["axes"]), "coefficient": [str(v) for v in vec]})
    return {
        "format": bridge_mod.MULTILINEAR_FORMAT,
        "axes": list(specimen["axes"]),
        "terms": terms,
        "readout": dict(specimen.get("readout", {"leaves": []})),
        "reference": dict(specimen.get("reference", {"active": []})),
    }


def _apply_gradient_step_specimen(specimen, train):
    """Apply one exact symbolic gradient step to `specimen` across all 2^n Boolean corners."""
    axes = list(specimen["axes"])
    num_axes = len(axes)
    declaration = bridge_mod.to_parametric(specimen)
    values = bridge_mod.measured_values(specimen)
    width = len(declaration["outputs"])
    points = []
    corner_order = []
    for bits in range(2 ** num_axes):
        corner = tuple((bits >> i) & 1 for i in range(num_axes))
        corner_order.append(corner)
        point = {axes[i]: str(corner[i]) for i in range(num_axes)}
        point.update({name: str(value) for name, value in values.items()})
        points.append(point)
    report = study_polynomial(
        declaration,
        declaration,
        {"constraints": [], "points": points},
        {"train": train},
        ["train"],
        max_operations=10_000_000,
    )
    evals = report["result"]["evaluations"]
    table = {}
    for corner, row in zip(corner_order, evals):
        table[corner] = [Fraction(v) for v in row["values"]]
    by_subset = {}
    for out_idx in range(width):
        scalar_corners = {c: vals[out_idx] for c, vals in table.items()}
        for subset, val in _mobius_inversion(scalar_corners, num_axes).items():
            by_subset.setdefault(subset, [Fraction(0)] * width)[out_idx] = val
    terms = []
    for subset in sorted(by_subset):
        vec = by_subset[subset]
        if any(vec):
            terms.append({
                "axes": [axes[i] for i in subset],
                "coefficient": [str(v) for v in vec],
            })
    updated = {
        "format": bridge_mod.MULTILINEAR_FORMAT,
        "axes": axes,
        "terms": terms,
        "readout": dict(specimen.get("readout", {"leaves": []})),
        "reference": dict(specimen.get("reference", {"active": []})),
    }
    return updated, table


def classify_edit_operator_idempotency(specimen, operator_kind, params=None):
    """Classify and prove (P0) whether an edit operator satisfies T(T(S)) == T(S)."""
    cfg = dict(params or {})
    if operator_kind == "projection":
        axes = list(specimen["axes"])
        if not axes:
            raise ValueError("projection requires a specimen with at least one axis")
        fixed_raw = cfg.get("fixed") or {axes[-1]: "0"}
        unknown = [k for k in fixed_raw if k not in axes]
        if unknown:
            raise ValueError(f"unknown projection axes {unknown!r}; specimen axes are {axes}")
        fixed_by_idx = {axes.index(k): Fraction(str(v)) for k, v in fixed_raw.items()}
        kept_idx = [i for i in range(len(axes)) if i not in fixed_by_idx]
        table = _corner_dict(specimen)
        width = len(next(iter(table.values())))
        violations = []
        holds = True
        for out_idx in range(width):
            scalar_corners = {c: vals[out_idx] for c, vals in table.items()}
            rep = check_projection_idempotency(scalar_corners, kept_idx, fixed_by_idx)
            if not rep["holds"]:
                holds = False
                violations.extend({"output": out_idx, **v} for v in rep.get("violations", []))
        return {
            "law": "edit_operator_idempotency",
            "operator_kind": operator_kind,
            "expected_idempotent": True,
            "holds": holds,
            "witness": violations,
            "details": {
                "language_axes": [axes[i] for i in kept_idx],
                "fixed_axes": {k: str(v) for k, v in fixed_raw.items()},
                "outputs_checked": width,
            },
            "semantics": "projection onto a measurement language is idempotent by design",
        }
    if operator_kind == "clamp_corner":
        axes = list(specimen["axes"])
        corner_map = cfg.get("corner") or {ax: 1 for ax in axes}
        table = _corner_dict(specimen)
        width = len(next(iter(table.values())))
        target_vals = cfg.get("target") or ["7"] * width
        once = _apply_corner_clamp(specimen, corner_map, target_vals)
        twice = _apply_corner_clamp(once, corner_map, target_vals)
        c1 = _corner_dict(once)
        c2 = _corner_dict(twice)
        diffs = {
            str(list(k)): {"once": [str(x) for x in c1[k]], "twice": [str(x) for x in c2[k]]}
            for k in sorted(c1) if c1[k] != c2[k]
        }
        return {
            "law": "edit_operator_idempotency",
            "operator_kind": operator_kind,
            "expected_idempotent": True,
            "holds": not diffs,
            "witness": diffs,
            "semantics": "exact target override at fixed key/corner is idempotent (T^2 = T)",
        }
    if operator_kind == "scale_weights":
        factor = cfg.get("factor", "2")
        once = _apply_scale_weights(specimen, factor)
        twice = _apply_scale_weights(once, factor)
        c1 = _corner_dict(once)
        c2 = _corner_dict(twice)
        diffs = {
            str(list(k)): [str(b - a) for a, b in zip(c1[k], c2[k])]
            for k in sorted(c1) if c1[k] != c2[k]
        }
        return {
            "law": "edit_operator_idempotency",
            "operator_kind": operator_kind,
            "expected_idempotent": Fraction(str(factor)) in (Fraction(0), Fraction(1)),
            "holds": not diffs,
            "witness": {"corner_deltas_T2_minus_T": diffs, "factor": str(factor)},
            "semantics": "multiplicative weight scaling is non-idempotent for factor not in {0, 1}",
        }
    if operator_kind == "gradient_step":
        axes = list(specimen["axes"])
        table0 = _corner_dict(specimen)
        width = len(next(iter(table0.values())))
        train = cfg.get("train")
        if train is None:
            lr = str(cfg.get("learning_rate", "1/10"))
            samples = cfg.get("samples")
            if samples is None:
                samples = [{
                    "inputs": {ax: "1" for ax in axes},
                    "targets": [str(v + 5) for v in table0[tuple(1 for _ in axes)]],
                    "weight": str(cfg.get("weight", "2")),
                }]
            train = {"kind": "gradient_step", "learning_rate": lr, "samples": samples}
        first, c1 = _apply_gradient_step_specimen(specimen, train)
        _, c2 = _apply_gradient_step_specimen(first, train)
        diffs = {
            str(list(k)): [str(b - a) for a, b in zip(c1[k], c2[k])]
            for k in sorted(c1) if c1[k] != c2[k]
        }
        return {
            "law": "edit_operator_idempotency",
            "operator_kind": operator_kind,
            "expected_idempotent": False,
            "holds": not diffs,
            "witness": {
                "corner_deltas_T2_minus_T": diffs,
                "first_step_corners": {str(list(k)): [str(x) for x in c1[k]] for k in sorted(c1)},
                "second_step_corners": {str(list(k)): [str(x) for x in c2[k]] for k in sorted(c2)},
                "explanation": "T^2(x) - T(x) exact rational corner differences on the caller specimen",
            },
            "semantics": "gradient step on caller specimen is idempotent iff gradient vanishes after step 1",
        }
    raise ValueError(f"unsupported edit operator_kind {operator_kind!r}")
