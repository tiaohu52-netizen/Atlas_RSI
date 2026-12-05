"""区间求值：mpmath 区间算术下的 DAG 求值与符号捕获入口。"""

from fractions import Fraction
from mpmath import mp, mpf, exp as mp_exp, erf as mp_erf, sqrt as mp_sqrt
from .exact_graph_capture import forward

def iv_erf(x_iv):
    """Rigorous enclosure of erf over an interval, via monotonicity.

    erf is strictly increasing, so erf([a,b]) is contained in [erf(a), erf(b)]. Endpoint values come
    from mpf evaluation at working precision; the enclosure is then inflated by a guard margin that
    dominates the endpoint evaluation error at any reasonable working precision. The rigor therefore
    rests on the same trust base as the mpmath erf implementation itself, which the certificate states.
    """
    from mpmath import iv, mp, erf as mp_erf
    lo = mp_erf(x_iv.a)
    hi = mp_erf(x_iv.b)
    if lo > hi:
        lo, hi = hi, lo
    guard = mpf(10) ** (-(mp.dps - 5))
    width = abs(hi - lo)
    margin = width * guard + guard
    return iv.mpf([lo - margin, hi + margin])

def evaluate_iv(dag, node_id, bindings=None, cache=None):
    """Certified interval evaluation of a DAG node at exact rational inputs.

    Every arithmetic step uses mpmath iv directed rounding, so the output interval rigorously contains
    the true real value of the captured computation — except erf, whose enclosure is documented in
    iv_erf. Width contracts with working precision when the computation is numerically stable, which
    is the property probe_certified_evaluation measured.
    """
    from mpmath import iv
    if cache is None:
        cache = {}
    if node_id in cache:
        return cache[node_id]
    node = dag.nodes[node_id]
    op = node[0]
    if op == "const":
        value = iv.mpf(node[1]) / iv.mpf(node[2])
    elif op == "const_pi":
        value = iv.pi()
    elif op == "symbol":
        raw = (bindings or {}).get(node[1])
        if raw is None:
            raise ValueError(f"unbound symbol {node[1]!r} in interval evaluation")
        value = (iv.mpf(raw.numerator) / iv.mpf(raw.denominator)) if isinstance(raw, Fraction) else iv.mpf(raw)
    elif op in ("add", "mul", "div"):
        left = evaluate_iv(dag, node[1], bindings, cache)
        right = evaluate_iv(dag, node[2], bindings, cache)
        value = left + right if op == "add" else left * right if op == "mul" else left / right
    elif op == "neg":
        value = -evaluate_iv(dag, node[1], bindings, cache)
    elif op == "exp":
        value = iv.exp(evaluate_iv(dag, node[1], bindings, cache))
    elif op == "erf":
        value = iv_erf(evaluate_iv(dag, node[1], bindings, cache))
    elif op == "sqrt":
        inner = evaluate_iv(dag, node[1], bindings, cache)
        if inner.a < 0:
            # sqrt in this architecture only applies to variance + eps, which is strictly positive
            # for the true function. Naive interval arithmetic loses that to the dependency problem
            # (squares of correlated terms spuriously reach negative). Intersecting with [0, inf) is
            # rigorous: the true value lies in both the interval and the positive half-line.
            from mpmath import iv as _iv
            inner = _iv.mpf([max(inner.a, mpf(0)), inner.b])
        value = iv.sqrt(inner)
    else:
        raise ValueError(f"unknown dag op {op!r}")
    cache[node_id] = value
    return value

def capture_symbolic(cap, tokens, shadow):
    """One capture with all four knobs symbolic; returns (trace, knobs) for repeated box evaluation."""
    cap.router_trace = []
    knobs = [cap.symbolic(f"k{i}", shadow[i]) for i in range(4)]
    forward(cap, tokens, knobs)
    trace = cap.router_trace
    cap.router_trace = None
    return trace, knobs
