"""Mechanism-level explanation of a measured specimen.

The mixed finite differences stored in a multilinear specimen are exact
coordinates on the Boolean cube, so Shapley attributions and the uniform-
input Sobol variance decomposition can be computed in closed form rather
than estimated. These quantities describe the *fitted object*; how much of
the declared surface the measurements actually covered is reported
separately as ``coverage_ratio``, never upgraded by the decomposition.
"""

import math

from .active import FORMAT, NEWTON_FORMAT, NUMERIC_FORMAT, indices, magnitude, predict
from .envelope import FORMAT as ENVELOPE_FORMAT, interval as envelope_interval


def _coefficients(declaration):
    axes = tuple(declaration["axes"])
    coefficients = {}
    for term in declaration["terms"]:
        mask = sum(1 << axes.index(a) for a in term["axes"])
        coefficients[mask] = tuple(map(float, term["coefficient"]))
    return axes, coefficients


def _shapley(coefficients, n_axes, outputs):
    """Exact Shapley values for a multilinear form on {0,1}^n.

    Each unanimity term c_U * prod_U distributes c_U / |U| uniformly over
    its members; linearity of the Shapley value gives the sum below.
    """
    values = [[0.] * outputs for _ in range(n_axes)]
    for mask, vector in coefficients.items():
        size = mask.bit_count()
        if not size:
            continue
        for i in indices(mask):
            for j in range(outputs):
                values[i][j] += vector[j] / size
    return values


def _sobol(coefficients, n_axes, outputs):
    """Uniform-input Sobol variance components V_U for every term mask U.

    For independent Bernoulli(1/2) inputs the ANOVA component of set U is
    prod_{i in U}(x_i - 1/2) * sum_{W >= U} c_W / 2^|W\\U|, whose variance
    is the squared coefficient scaled by 4^-|U|.
    """
    # V_U can only be nonzero when U sits inside some nonzero term's support,
    # so enumerate subsets of measured terms instead of the whole cube.
    candidates = set()
    for w in coefficients:
        sub = w
        while True:
            candidates.add(sub)
            if not sub:
                break
            sub = (sub - 1) & w
    variances = {}
    for mask in sorted(candidates):
        size = mask.bit_count()
        if not size:
            continue
        row = []
        for j in range(outputs):
            closed = math.fsum(v[j] * 0.5 ** (w.bit_count() - size)
                               for w, v in coefficients.items() if w & mask == mask)
            row.append(closed * closed * 0.25 ** size)
        variances[mask] = tuple(row)
    return variances


def _sign_reversals(coefficients, axes, outputs, tolerance):
    rows = [[] for _ in range(outputs)]
    for mask, vector in coefficients.items():
        if mask.bit_count() != 2 or magnitude(vector) <= tolerance:
            continue
        i, j = list(indices(mask))
        for out in range(outputs):
            joint = vector[out]
            singles = [coefficients.get(1 << i, (0.,) * outputs)[out],
                       coefficients.get(1 << j, (0.,) * outputs)[out]]
            if all(abs(s) > tolerance for s in singles):
                if math.copysign(1, singles[0]) == math.copysign(1, singles[1]) \
                        and math.copysign(1, joint) != math.copysign(1, singles[0]):
                    kind = "sign_reversal"
                elif math.copysign(1, singles[0]) == math.copysign(1, singles[1]) == math.copysign(1, joint):
                    kind = "synergy"
                else:
                    kind = "mixed"
            else:
                kind = "pure_interaction"
            rows[out].append(dict(axes=[axes[i], axes[j]], kind=kind,
                                  singleton_effects=singles, joint=joint))
    return rows


def _counterfactuals(coefficients, axes, outputs, tolerance):
    n_axes = len(axes)
    if n_axes > 16:
        return [[] for _ in range(outputs)]
    base = predict(coefficients, 0)
    scored = [[] for _ in range(outputs)]
    for mask in range(1, 1 << n_axes):
        delta = [v - b for v, b in zip(predict(coefficients, mask), base)]
        for out in range(outputs):
            scored[out].append((abs(delta[out]), -mask.bit_count(), -mask, mask, delta[out]))
    rows = [[] for _ in range(outputs)]
    for out in range(outputs):
        for _, _, _, mask, value in sorted(scored[out], reverse=True)[:3]:
            if abs(value) <= tolerance:
                break
            rows[out].append(dict(changed=[axes[i] for i in indices(mask)],
                                  delta=value,
                                  value=list(predict(coefficients, mask))))
    return rows


def _explain_multilinear(declaration, result, tolerance):
    axes, coefficients = _coefficients(declaration)
    outputs = len(next(iter(coefficients.values())))
    n_axes = len(axes)
    refined = bool(declaration.get("refinements")) or bool(declaration.get("continuous_axes"))
    shapley = _shapley(coefficients, n_axes, outputs)
    variances = _sobol(coefficients, n_axes, outputs)
    totals = [math.fsum(v[j] for v in variances.values()) for j in range(outputs)]
    reversals = _sign_reversals(coefficients, axes, outputs, tolerance)
    counterfactuals = _counterfactuals(coefficients, axes, outputs, tolerance)
    out_rows = []
    for j in range(outputs):
        shares = {}
        for mask, variance in variances.items():
            order = mask.bit_count()
            shares[order] = shares.get(order, 0.) + variance[j]
        order_share = {k: (v / totals[j] if totals[j] else 0.) for k, v in sorted(shares.items())}
        roles = {}
        for i, name in enumerate(axes):
            involved = [m for m, v in coefficients.items()
                        if m & (1 << i) and abs(v[j]) > tolerance]
            if not involved:
                roles[name] = "inactive"
            elif any(m.bit_count() > 1 for m in involved):
                roles[name] = "interacting"
            else:
                roles[name] = "main_effect"
        out_rows.append(dict(
            output=j,
            shapley={axes[i]: shapley[i][j] for i in range(n_axes)},
            order_variance_share=order_share,
            total_variance=totals[j],
            axis_roles=roles,
            sign_reversals=reversals[j],
            counterfactuals=counterfactuals[j],
        ))
    measured = result.get("observed_inputs") if result else None
    possible = result.get("possible_inputs") if result else None
    summary = _summary_zh(axes, out_rows, refined)
    return dict(
        format=declaration["format"], axes=list(axes), outputs=out_rows,
        method="mixed finite differences; closed-form Shapley and uniform-input Sobol on the fitted object",
        exact_decomposition=not refined,
        decomposition_note=("specimen carries interior refinements; corner-level decomposition is partial"
                            if refined else None),
        coverage_ratio=(measured / possible if measured is not None and possible else None),
        summary_zh=summary,
    )


def _summary_zh(axes, out_rows, refined):
    parts = []
    for row in out_rows:
        active = [(a, v) for a, v in row["shapley"].items() if abs(v) > 1e-12]
        shapley_text = "，".join(f"{a}={v:.4g}" for a, v in active) or "无显著归因"
        interactions = [r for r in row["sign_reversals"]]
        inter_text = ("；交互：" + "，".join(
            f"{'×'.join(r['axes'])}({r['kind']}, {r['joint']:.4g})" for r in interactions)
            if interactions else "")
        parts.append(f"输出 {row['output']}：Shapley 归因 {shapley_text}{inter_text}")
    note = "；含内部细化项，角点分解为部分覆盖" if refined else ""
    return "。".join(parts) + note + "。"


def _explain_envelope(declaration, result, tolerance):
    axes = tuple(declaration["axes"])
    constant = float(declaration["lipschitz"])
    samples = {tuple(map(float, row["point"])): tuple(map(float, row["value"]))
               for row in declaration["samples"]}
    domain = [tuple(map(float, b)) for b in declaration["domain"]]
    corners = []
    for bits in range(1 << len(axes)):
        corners.append(tuple(domain[i][(bits >> i) & 1] for i in range(len(axes))))
    center = tuple(0.5 * (lo + hi) for lo, hi in domain)
    candidates = corners + [center]
    outputs = len(next(iter(samples.values())))
    out_rows = []
    for j in range(outputs):
        widest = None
        for point in candidates:
            lower, upper = envelope_interval(samples, constant, point)
            width = upper[j] - lower[j]
            if widest is None or width > widest["width"]:
                widest = dict(point=list(point), width=width)
        out_rows.append(dict(
            output=j, kind="interval_envelope", constant=constant,
            sample_count=len(samples),
            sample_range=[min(y[j] for y in samples.values()),
                          max(y[j] for y in samples.values())],
            widest_uncertainty_probe=widest,
        ))
    summary = "；".join(
        f"输出 {row['output']}：Lipschitz 包络（L={row['constant']:.4g}，{row['sample_count']} 个锚点），"
        f"最宽未测区间宽度 {row['widest_uncertainty_probe']['width']:.4g}"
        for row in out_rows) + "。"
    return dict(
        format=declaration["format"], axes=list(axes), outputs=out_rows,
        method="outward-rounded Lipschitz envelope; uncertainty probe over domain corners",
        exact_decomposition=False,
        decomposition_note="envelope specimens bound intervals instead of identifying coefficients",
        coverage_ratio=None,
        summary_zh=summary,
    )


def explain(declaration, result=None, tolerance=1e-6):
    """Explain a specimen declaration, optionally with its research report."""
    fmt = declaration.get("format")
    if fmt == ENVELOPE_FORMAT:
        return _explain_envelope(declaration, result, tolerance)
    if fmt in (FORMAT, NEWTON_FORMAT, NUMERIC_FORMAT):
        return _explain_multilinear(declaration, result, tolerance)
    raise ValueError(f"unsupported specimen format for explanation: {fmt!r}")
