"""敏感度：雅可比、区域证书叙述、认证敏感度矩阵与全景。"""

from fractions import Fraction
from mpmath import mp, mpf, exp as mp_exp, erf as mp_erf, sqrt as mp_sqrt
from .exact_graph_capture import forward
from .exact_graph_certification import _capture_bindings, certify_conditions_box, evaluate_box_conditions_affine
from .exact_graph_intervals import capture_symbolic

def dag_jacobian(dag, node_id, symbols):
    """Exact partial derivatives of one DAG node w.r.t. knob symbols, as new DAG nodes.

    Forward-mode sweep in construction order applying the chain rule through every operation type
    the capture emits. The derivatives are exact within the capture's region — they are derivatives
    of the computation itself, not finite differences. exp/sqrt stay inside the DAG; erf's derivative
    needs 2/sqrt(pi), and pi enters through the exact const_pi node. Results evaluate with the same
    machinery as any capture: mpf at exact points, certified intervals, affine forms.
    """
    zero = dag.constant(Fraction(0))
    one = dag.constant(Fraction(1))
    half = dag.constant(Fraction(1, 2))
    two = dag.constant(Fraction(2))
    # snapshot: differentiation itself appends nodes to the shared DAG; only the original
    # computation nodes participate in the sweep
    original = list(dag.nodes)
    size = len(original)
    derivs = [{name: zero for name in symbols} for _ in range(size)]
    for index, node in enumerate(original):
        if node[0] == "symbol" and node[1] in symbols:
            derivs[index][node[1]] = one
    two_over_root_pi = dag.div(two, dag.sqrt(dag.pi()))
    for index in range(size):
        op, args = original[index][0], original[index][1:]
        if op in ("const", "const_pi", "symbol"):
            continue
        for name in symbols:
            if op == "add":
                acc = dag.add(derivs[args[0]][name], derivs[args[1]][name])
            elif op == "neg":
                acc = dag.neg(derivs[args[0]][name])
            elif op == "mul":
                acc = dag.add(dag.mul(derivs[args[0]][name], args[1]),
                              dag.mul(args[0], derivs[args[1]][name]))
            elif op == "div":
                acc = dag.div(dag.sub(dag.mul(derivs[args[0]][name], args[1]),
                                      dag.mul(args[0], derivs[args[1]][name])),
                              dag.mul(args[1], args[1]))
            elif op == "exp":
                acc = dag.mul(derivs[args[0]][name], index)
            elif op == "sqrt":
                acc = dag.div(dag.mul(half, derivs[args[0]][name]), index)
            elif op == "erf":
                square = dag.mul(args[0], args[0])
                factor = dag.mul(two_over_root_pi, dag.exp(dag.neg(square)))
                acc = dag.mul(factor, derivs[args[0]][name])
            else:
                raise ValueError(f"unknown dag op {op!r}")
            derivs[index][name] = acc
    return {name: derivs[node_id][name] for name in symbols}

def dag_all_jacobians(dag, symbols):
    """One forward sweep computing exact derivatives of EVERY node w.r.t. all symbols.

    dag_jacobian re-runs the sweep per output — quadratic in node count when the DAG grows from
    appended derivative nodes (observed as MemoryError at 256 outputs). Differentiation is a global
    property of the DAG: one pass yields every node's derivative, hash-consed sharing keeps memory
    linear. Returns {node_id: {symbol: derivative_node_id}}.
    """
    zero = dag.constant(Fraction(0))
    one = dag.constant(Fraction(1))
    half = dag.constant(Fraction(1, 2))
    two = dag.constant(Fraction(2))
    original = list(dag.nodes)
    size = len(original)
    derivs = [{name: zero for name in symbols} for _ in range(size)]
    for index, node in enumerate(original):
        if node[0] == "symbol" and node[1] in symbols:
            derivs[index][node[1]] = one
    two_over_root_pi = dag.div(two, dag.sqrt(dag.pi()))
    for index in range(size):
        op, args = original[index][0], original[index][1:]
        if op in ("const", "const_pi", "symbol"):
            continue
        for name in symbols:
            if op == "add":
                acc = dag.add(derivs[args[0]][name], derivs[args[1]][name])
            elif op == "neg":
                acc = dag.neg(derivs[args[0]][name])
            elif op == "mul":
                acc = dag.add(dag.mul(derivs[args[0]][name], args[1]),
                              dag.mul(args[0], derivs[args[1]][name]))
            elif op == "div":
                acc = dag.div(dag.sub(dag.mul(derivs[args[0]][name], args[1]),
                                      dag.mul(args[0], derivs[args[1]][name])),
                              dag.mul(args[1], args[1]))
            elif op == "exp":
                acc = dag.mul(derivs[args[0]][name], index)
            elif op == "sqrt":
                acc = dag.div(dag.mul(half, derivs[args[0]][name]), index)
            elif op == "erf":
                square = dag.mul(args[0], args[0])
                factor = dag.mul(two_over_root_pi, dag.exp(dag.neg(square)))
                acc = dag.mul(factor, derivs[args[0]][name])
            else:
                raise ValueError(f"unknown dag op {op!r}")
            derivs[index][name] = acc
    return {index: dict(row) for index, row in enumerate(derivs)}

def region_certificate_narrative(report):
    """Human-readable rendering of a region certificate — every number traced to the report.

    Interpretability is not an added layer here: the certificate IS the exact object, and the
    narrative only translates it. No number appears that is not in the source report.
    """
    lines = []
    certified = report.get("certified_volume_fraction")
    if certified is not None:
        tokens = report.get("tokens")
        leaves = report.get("certified_leaves")
        exhausted = report.get("depth_exhausted_boxes")
        if certified == 1.0:
            lines.append(f"Token sequence {tokens}: the entire continuous knob domain [0,1]^4 is certified "
                         f"as a single router region — {leaves} certified leaf box(es), zero unresolved. "
                         f"Every point of the continuum shares one branch path; the captured DAG is the "
                         f"exact function everywhere, not at samples.")
        else:
            lines.append(f"Token sequence {tokens}: certified single-region coverage is {certified:.4f} "
                         f"of the domain volume ({leaves} certified leaves); {exhausted} box(es) reached "
                         f"depth {report.get('max_depth')} unresolved — they are boundary candidates, "
                         f"honestly reported rather than silently certified.")
        lines.append("Semantics: positive margins mean every point of a certified box shares one branch "
                     "path — a rigorous continuum certificate, not statistical evidence.")
    elif report.get("certified") is True:
        decisions = report.get("decisions", [])
        margins = [row.get("min_margin_affine_lower", row.get("min_margin_interval_lower")) for row in decisions]
        positive = sum(1 for m in margins if m and m > 0)
        lines.append(f"Single box certified: {positive}/{len(margins)} router margins strictly positive "
                     f"over the whole box; hat branches stable: {report.get('hats_stable')}. "
                     f"The capture is exact on the entire box continuum.")
    else:
        lines.append("Certification failed for this box: at least one margin does not exclude zero — "
                     "the box may straddle a decision boundary. This is a honest negative, not an error.")
    return "\n".join(lines)

def certified_sensitivity(cap, tokens, shadow, box, position, output, dps=20):
    """The first complete continuous attribution certificate: rigorous sensitivity ranges.

    Composition of the two exact machines: (1) certify the box is a single region — required because
    the DAG derivative is the derivative of the captured branch path, valid strictly inside the
    region; (2) evaluate the exact Jacobian nodes over the box with affine arithmetic, yielding
    rigorous enclosures of the output's sensitivity to each knob across the whole continuum of the
    box. Not finite differences, not sampling: the derivative object itself, enclosed rigorously.
    """
    from atlas_runtime.specimens.continuous import affine as affine_ops
    trace, knobs = capture_symbolic(cap, tokens, shadow)
    region = evaluate_box_conditions_affine(cap, trace, knobs, box, dps)
    report = {
        "format": "atlas-sensitivity-certificate-v1",
        "tokens": tokens,
        "box": [[str(b[0]), str(b[1])] for b in box],
        "position": position,
        "output": output,
        "region_certified": region["certified"],
    }
    if not region["certified"]:
        report["status"] = "region_not_certified"
        report["semantics"] = "the derivative is valid strictly inside one region; subdivide first"
        return report
    captured = forward(cap, tokens, knobs)
    target = captured[position][output].node
    jacobian = dag_jacobian(cap.dag, target, [f"k{i}" for i in range(4)])
    from mpmath import mp as _mp
    _mp.dps = dps

    def fmp(f):
        return mpf(f.numerator) / mpf(f.denominator) if isinstance(f, Fraction) else mpf(f)

    bindings = {}
    for i, (lo, hi) in enumerate(box):
        bindings[f"k{i}"] = affine_ops.Affine.variable((fmp(lo) + fmp(hi)) / 2, (fmp(hi) - fmp(lo)) / 2, ("knob", i))
    evaluator = affine_ops.AffineEvaluator()
    sensitivities = {}
    cache = {}
    for name, node in jacobian.items():
        form = affine_ops.evaluate_affine(cap.dag, node, evaluator, bindings, cache)
        lo, hi = form.range()
        sensitivities[name] = {"lower": float(lo), "upper": float(hi), "width": float(hi - lo)}
    report["status"] = "certified"
    report["sensitivities"] = sensitivities
    report["semantics"] = ("rigorous enclosures of d(output)/d(knob) over the whole certified region: "
                           "exact derivative objects evaluated in affine arithmetic — every point of the "
                           "continuum has its sensitivity inside these intervals")
    return report

def certified_sensitivity_matrix(cap, tokens, shadow, box, dps=20, positions=None):
    """Full attribution panorama: rigorous sensitivity intervals for every output x knob.

    One capture, one region certification, then all 64 outputs per position share the affine
    evaluation cache — cost is sublinear in output count because the DAG is shared. The matrix is
    the human-readable attribution map of the continuous specimen: which knobs drive which outputs,
    with certified signs where determinable.
    """
    from atlas_runtime.specimens.continuous import affine as affine_ops
    trace, knobs = capture_symbolic(cap, tokens, shadow)
    region = evaluate_box_conditions_affine(cap, trace, knobs, box, dps)
    if not region["certified"]:
        return {"format": "atlas-sensitivity-matrix-v1", "status": "region_not_certified",
                "tokens": tokens}
    captured = forward(cap, tokens, knobs)
    from mpmath import mp as _mp
    _mp.dps = dps

    def fmp(f):
        return mpf(f.numerator) / mpf(f.denominator) if isinstance(f, Fraction) else mpf(f)

    bindings = {}
    for i, (lo, hi) in enumerate(box):
        bindings[f"k{i}"] = affine_ops.Affine.variable((fmp(lo) + fmp(hi)) / 2, (fmp(hi) - fmp(lo)) / 2, ("knob", i))
    evaluator = affine_ops.AffineEvaluator()
    positions = positions if positions is not None else range(len(captured))
    symbols = [f"k{i}" for i in range(4)]
    all_jacobians = dag_all_jacobians(cap.dag, symbols)
    matrix = {}
    cache = {}
    for position in positions:
        rows = {}
        for output in range(len(captured[position])):
            row = {}
            for name in symbols:
                node = all_jacobians[captured[position][output].node][name]
                form = affine_ops.evaluate_affine(cap.dag, node, evaluator, bindings, cache)
                lo, hi = form.range()
                row[name] = {"lower": float(lo), "upper": float(hi)}
            rows[output] = row
        matrix[position] = rows
    return {
        "format": "atlas-sensitivity-matrix-v1",
        "status": "certified",
        "tokens": tokens,
        "positions": len(matrix),
        "outputs_per_position": len(next(iter(matrix.values()))) if matrix else 0,
        "matrix": matrix,
    }

def sensitivity_panorama(matrix_report, top=8):
    """Human-readable attribution panorama: strongest certified influences first.

    Every statement is traceable to matrix entries — sign certified positive/negative only when the
    whole interval is one-sided; honestly undetermined otherwise.
    """
    if matrix_report.get("status") != "certified":
        return "sensitivity matrix unavailable: region not certified"
    entries = []
    for position, rows in matrix_report["matrix"].items():
        for output, row in rows.items():
            for knob, interval in row.items():
                strength = max(abs(interval["lower"]), abs(interval["upper"]))
                entries.append({"position": position, "output": output, "knob": knob,
                                "lower": interval["lower"], "upper": interval["upper"],
                                "strength": strength})
    entries.sort(key=lambda e: -e["strength"])
    lines = [f"Attribution panorama for tokens {matrix_report['tokens']}: strongest certified influences."]
    for entry in entries[:top]:
        lo, hi = entry["lower"], entry["upper"]
        if lo > 0:
            verdict = "strictly positive"
        elif hi < 0:
            verdict = "strictly negative"
        else:
            verdict = "sign undetermined"
        lines.append(f"- position {entry['position']} output {entry['output']} vs {entry['knob']}: "
                     f"[{lo:+.3f}, {hi:+.3f}] — {verdict}")
    counts = {"positive": 0, "negative": 0, "undetermined": 0}
    total = 0
    for entry in entries:
        total += 1
        if entry["lower"] > 0:
            counts["positive"] += 1
        elif entry["upper"] < 0:
            counts["negative"] += 1
        else:
            counts["undetermined"] += 1
    lines.append(f"Across all {total} output-knob pairs: {counts['positive']} strictly positive, "
                 f"{counts['negative']} strictly negative, {counts['undetermined']} sign-undetermined.")
    return "\n".join(lines)

def captured_sensitivity(cap, box, output, position=0, dps=20):
    from atlas_runtime.specimens.continuous import affine as affine_ops
    certification = certify_conditions_box(cap, box, dps)
    report = {
        "format": "atlas-captured-sensitivity-v1",
        "box": [[str(lo), str(hi)] for lo, hi in box],
        "position": position,
        "output": output,
        "region_certified": certification["certified"],
    }
    if not certification["certified"]:
        report["status"] = "region_not_certified"
        return report
    bindings = _capture_bindings(cap, box, dps)
    evaluator = affine_ops.AffineEvaluator()
    cache = {}
    outputs = cap.outputs
    if outputs and isinstance(outputs[0], list):
        target = outputs[position][output].node
    else:
        target = outputs[output].node
    jacobian = dag_jacobian(cap.dag, target, list(cap.symbol_names))
    sensitivities = {}
    for name, node in jacobian.items():
        form = affine_ops.evaluate_affine(cap.dag, node, evaluator, bindings, cache)
        low, high = form.range()
        sensitivities[name] = {"lower": float(low), "upper": float(high), "width": float(high - low)}
    report["status"] = "certified"
    report["sensitivities"] = sensitivities
    return report
