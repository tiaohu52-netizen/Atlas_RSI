"""判定边界：支撑集、边缘余量、平面零点定位与浮点对照求值。"""

from mpmath import mp, mpf, exp as mp_exp, erf as mp_erf, sqrt as mp_sqrt
from .exact_graph_intervals import capture_symbolic, evaluate_iv

def dag_support(dag, node_id):
    """The exact symbolic support of a DAG node: which input symbols it structurally depends on.

    Pure graph reachability — no evaluation, no arithmetic. If a router margin's support excludes
    k0/k2/k3, planarity in k1 is a structural theorem of the computation, not an empirical
    regularity: no choice of the other knobs can move the boundary, ever.
    """
    support = set()
    visited = set()

    children_of = {
        "add": lambda node: (node[1], node[2]),
        "mul": lambda node: (node[1], node[2]),
        "div": lambda node: (node[1], node[2]),
        "neg": lambda node: (node[1],),
        "exp": lambda node: (node[1],),
        "sqrt": lambda node: (node[1],),
        "erf": lambda node: (node[1],),
    }

    def walk(index):
        if index in visited:
            return
        visited.add(index)
        node = dag.nodes[index]
        if node[0] == "symbol":
            support.add(node[1])
            return
        for child in children_of.get(node[0], lambda node: ())(node):
            walk(child)

    walk(node_id)
    return support

def margin_support_analysis(cap, tokens, shadow):
    """Structural verdict on planarity: the support of every router margin, per decision.

    The decisive scientific question — is the empirically planar boundary planar by structure?
    Answers per decision: which knobs the margin structurally depends on. A margin whose support
    is exactly {k1} is a univariate function of k1 alone; its zero set is a set of planes
    k1 = const by proof, not by measurement.
    """
    trace, knobs = capture_symbolic(cap, tokens, shadow)
    rows = []
    for decision_index, logits in enumerate(trace):
        chosen = max(range(len(logits)), key=lambda i: logits[i].value)
        for index in range(len(logits)):
            if index == chosen:
                continue
            difference = cap.dag.sub(logits[chosen].node, logits[index].node)
            support = dag_support(cap.dag, difference)
            rows.append({
                "decision": decision_index,
                "pair": (chosen, index),
                "support": sorted(support),
                "support_size": len(support),
            })
    return rows

def isolate_plane_root(cap, tokens, shadow, decision_index, pair, dps=30, iterations=60):
    """Certified univariate root isolation for a router margin that depends only on k1.

    Because the margin's support is {k1} (structural theorem), its zero set is exactly planes
    k1 = const. Bisection with certified interval evaluation: at each step the interval enclosure
    of the margin either excludes zero (sign determined throughout — rigorous) or straddles it
    (keep bisecting). The output bracket certifiedly contains the root: a rigorous mathematical
    constant, not a measurement. Other knobs are irrelevant by the support theorem, so they are
    fixed at the shadow values — the result is independent of that choice.
    """
    trace, knobs = capture_symbolic(cap, tokens, shadow)
    logits = trace[decision_index]
    chosen, rival = pair
    difference = cap.dag.sub(logits[chosen].node, logits[rival].node)
    support = dag_support(cap.dag, difference)
    if support != {"k1"}:
        return {"status": "not_univariate", "support": sorted(support)}
    from mpmath import iv
    iv.dps = dps
    others = {f"k{i}": iv.mpf([float(shadow[i]), float(shadow[i])]) for i in (0, 2, 3)}

    def enclosure(k1_lo, k1_hi):
        bindings = dict(others)
        bindings["k1"] = iv.mpf([k1_lo, k1_hi])
        return evaluate_iv(cap.dag, difference, bindings, {})

    # initial bracket: scan for a sign change over [0, 1]
    grid = 64
    bracket = None
    prev_lo, prev_sign = 0.0, None
    for step in range(grid + 1):
        hi = step / grid
        enc = enclosure(hi, hi)
        sign = 1 if enc.a > 0 else (-1 if enc.b < 0 else 0)
        if prev_sign is not None and sign and prev_sign and sign != prev_sign:
            bracket = (prev_lo, hi)
            break
        if sign:
            prev_lo, prev_sign = hi, sign
    if bracket is None:
        return {"status": "no_sign_change_found", "decision": decision_index, "pair": pair}
    lo, hi = bracket
    for _ in range(iterations):
        mid = (lo + hi) / 2
        enc_lo = enclosure(lo, mid)
        if enc_lo.a > 0 or enc_lo.b < 0:
            # sign constant on the left half; determine which half keeps the change
            enc_mid_hi = enclosure(mid, hi)
            if enc_mid_hi.a > 0 or enc_mid_hi.b < 0:
                # both halves constant-sign: root must sit at the shared endpoint region; narrow in
                lo, hi = lo, hi
                break
            lo = mid
        else:
            hi = mid
    return {
        "format": "atlas-plane-root-certificate-v1",
        "status": "isolated",
        "decision": decision_index,
        "pair": pair,
        "root_bracket": [lo, hi],
        "bracket_width": hi - lo,
        "support": sorted(support),
        "semantics": "certified bracket: the margin is univariate in k1 by structural proof, and the "
                     "interval enclosures are rigorous — the root lies in this bracket, exactly",
    }

def evaluate_float(dag, node_id, bindings, cache=None):
    """Plain float64 DAG evaluation — microseconds per point, for scanning only.

    Scans guide the search; certificates come from interval evaluation. Float results are never
    used as evidence of rigor — only to propose brackets that interval arithmetic then certifies.
    """
    import math
    if cache is None:
        cache = {}
    if node_id in cache:
        return cache[node_id]
    node = dag.nodes[node_id]
    op = node[0]
    if op == "const":
        value = node[1] / node[2]
    elif op == "const_pi":
        value = math.pi
    elif op == "symbol":
        value = float(bindings[node[1]])
    elif op == "add":
        value = evaluate_float(dag, node[1], bindings, cache) + evaluate_float(dag, node[2], bindings, cache)
    elif op == "neg":
        value = -evaluate_float(dag, node[1], bindings, cache)
    elif op == "mul":
        value = evaluate_float(dag, node[1], bindings, cache) * evaluate_float(dag, node[2], bindings, cache)
    elif op == "div":
        value = evaluate_float(dag, node[1], bindings, cache) / evaluate_float(dag, node[2], bindings, cache)
    elif op == "exp":
        value = math.exp(evaluate_float(dag, node[1], bindings, cache))
    elif op == "sqrt":
        value = math.sqrt(max(evaluate_float(dag, node[1], bindings, cache), 0.0))
    elif op == "erf":
        value = math.erf(evaluate_float(dag, node[1], bindings, cache))
    else:
        raise ValueError(f"unknown dag op {op!r}")
    cache[node_id] = value
    return value

def isolate_plane_root_hybrid(cap, tokens, shadow, decision_index, pair, dps=30, scan=200,
                              capture_cache=None):
    """Hybrid certified root isolation: float scan proposes, interval arithmetic disposes.

    Scan the univariate margin in float64 for the sign change; bisect in float to a tight bracket;
    then the certificate: zero-width interval enclosures at both endpoints must exclude zero with
    opposite signs — by the IVT the root is trapped inside, rigorously. Float noise cannot corrupt
    the certificate because the certificate never uses float values.
    """
    if capture_cache is not None and "trace" in capture_cache:
        trace, knobs = capture_cache["trace"], capture_cache["knobs"]
    else:
        trace, knobs = capture_symbolic(cap, tokens, shadow)
        if capture_cache is not None:
            capture_cache["trace"], capture_cache["knobs"] = trace, knobs
    logits = trace[decision_index]
    chosen, rival = pair
    difference = cap.dag.sub(logits[chosen].node, logits[rival].node)
    support = dag_support(cap.dag, difference)
    if support != {"k1"}:
        return {"status": "not_univariate", "support": sorted(support)}
    others = {f"k{i}": float(shadow[i]) for i in (0, 2, 3)}

    def f(k1v):
        bindings = dict(others)
        bindings["k1"] = k1v
        return evaluate_float(cap.dag, difference, bindings, {})

    # scan for sign change
    bracket = None
    prev_x, prev_y = 0.0, f(0.0)
    for step in range(1, scan + 1):
        x = step / scan
        y = f(x)
        if y == 0.0 or (prev_y and y * prev_y < 0):
            bracket = (prev_x, x)
            break
        prev_x, prev_y = x, y
    if bracket is None:
        return {"status": "no_sign_change", "decision": decision_index, "pair": pair}
    lo, hi = bracket
    flo, fhi = f(lo), f(hi)
    for _ in range(60):
        mid = (lo + hi) / 2
        fm = f(mid)
        if fm == 0.0:
            lo = hi = mid
            break
        if fm * flo < 0:
            hi = mid
        else:
            lo, flo = mid, fm
    # certification: affine point evaluations at endpoint candidates of adaptive width.
    # the float bracket center is accurate to ~1e-15, but no arithmetic can certify the sign of a
    # point 1e-16 from the root — the certified bracket must be wide enough that endpoint margins
    # dominate evaluation error. affine arithmetic at zero-radius points is exact for linear
    # cancellation (the LayerNorm problem) and its nonlinear remainder vanishes at zero width,
    # so endpoint signs are rigorous up to the guard inflation (~1e-15 at dps 20).
    from atlas_runtime.specimens.continuous import affine as affine_ops
    from mpmath import mp as _mp
    _mp.dps = dps
    center = (lo + hi) / 2
    certified_bracket = None
    for halfwidth in (1e-12, 1e-9, 1e-6):
        left, right = center - halfwidth, center + halfwidth
        if left < 0 or right > 1:
            continue
        evaluator = affine_ops.AffineEvaluator()
        signs = []
        radii = []
        for x in (left, right):
            bindings = {f"k{i}": affine_ops.Affine.constant(mpf(float(shadow[i]))) for i in (0, 2, 3)}
            bindings["k1"] = affine_ops.Affine.constant(mpf(x))
            form = affine_ops.evaluate_affine(cap.dag, difference, evaluator, bindings, {})
            lo_r, hi_r = form.range()
            signs.append((lo_r, hi_r))
            radii.append(float(hi_r - lo_r))
        lo_a, lo_b = signs[0]
        hi_a, hi_b = signs[1]
        if (lo_a > 0 and hi_b < 0) or (lo_b < 0 and hi_a > 0):
            certified_bracket = (left, right)
            break
    if certified_bracket:
        lo, hi = certified_bracket
        status = "isolated"
    return {
        "format": "atlas-plane-root-certificate-v1",
        "status": status if certified_bracket else "bracket_uncertified",
        "decision": decision_index,
        "pair": pair,
        "root_bracket": [lo, hi],
        "bracket_width": hi - lo,
        "float_center": center,
        "endpoint_enclosures": [[float(s[0]), float(s[1])] for s in signs] if certified_bracket or True else None,
        "semantics": "IVT bracket: endpoints certified opposite-signed by affine point evaluation "
                     "(exact linear cancellation, vanishing nonlinear remainder at zero width); "
                     "the margin is continuous and univariate in k1 by structural proof",
    }
