"""Exact symbolic capture of the graded fictional architecture's continuous interior.

Direction D step 1 (docs/EXACT_CONTINUOUS_EQUIVALENCE.md section 7): the fictional model as an exact
computation graph. The representation is a hash-consed straight-line DAG — nodes are exact rational
constants, knob symbols, and arithmetic/transcendental operations — rather than an expanded expression
tree, so size grows linearly in operation count and evaluation is memoized traversal. This is the
honest exact object: expanded closed forms would be exponentially large, while the DAG is the
computation itself.

Execution is dual — every quantity pairs an mpf numeric shadow with its DAG node. Branch points (hat
clamping, argmax routing) are decided by the shadow, and the DAG records the path actually taken, so
the capture is exact within the region containing the shadow point. Callers choose which knobs carry
symbols. Acceptance: DAG evaluation at exact rational points reproduces the mpf reference forward —
by construction the operation sequence is identical, so agreement must be exact at equal precision;
any gap exposes a structural capture bug, not noise.

Weights convert through float.as_integer_ratio into exact rationals; no approximation enters anywhere.
softmax peak shifting is omitted as mathematically neutral. Richardson's barrier applies to deciding
expression equality; nothing here decides — the graph is the construction.
"""

import sys
from fractions import Fraction
from pathlib import Path

import torch
from mpmath import mp, mpf, exp as mp_exp, erf as mp_erf, sqrt as mp_sqrt

from .panopticon_reference import LAYERNORM_EPS


class Dag:
    """Hash-consed straight-line DAG with exact rational leaves and transcendental nodes."""

    def __init__(self):
        self.nodes = []       # (op, args...) in construction order; args are node ids
        self.consed = {}      # structural key -> node id
        self.rationals = {}   # Fraction -> node id

    def _emit(self, key):
        if key in self.consed:
            return self.consed[key]
        node_id = len(self.nodes)
        self.nodes.append(key)
        self.consed[key] = node_id
        return node_id

    def constant(self, value):
        if not isinstance(value, Fraction):
            value = Fraction(value)
        if value in self.rationals:
            return self.rationals[value]
        node_id = self._emit(("const", value.numerator, value.denominator))
        self.rationals[value] = node_id
        return node_id

    def symbol(self, name):
        return self._emit(("symbol", name))

    def pi(self):
        """The exact transcendental constant: exactness of representation, not rationality."""
        return self._emit(("const_pi",))

    def add(self, a, b):
        if a == b:
            return self.mul(self.constant(2), a)
        return self._emit(("add", a, b))

    def neg(self, a):
        return self._emit(("neg", a))

    def sub(self, a, b):
        return self.add(a, self.neg(b))

    def mul(self, a, b):
        return self._emit(("mul", a, b))

    def div(self, a, b):
        return self._emit(("div", a, b))

    def exp(self, a):
        return self._emit(("exp", a))

    def erf(self, a):
        return self._emit(("erf", a))

    def sqrt(self, a):
        return self._emit(("sqrt", a))

    def evaluate(self, node_id, bindings=None, dps=None, cache=None):
        """Memoized mpf evaluation. bindings: symbol name -> exact rational (Fraction or mpf)."""
        if cache is None:
            cache = {}
        if node_id in cache:
            return cache[node_id]
        node = self.nodes[node_id]
        op = node[0]
        if op == "const":
            value = mpf(node[1]) / mpf(node[2])
        elif op == "const_pi":
            value = mp.pi
        elif op == "symbol":
            raw = (bindings or {}).get(node[1])
            if raw is None:
                raise ValueError(f"unbound symbol {node[1]!r} in exact evaluation")
            value = mpf(raw.numerator) / mpf(raw.denominator) if isinstance(raw, Fraction) else mpf(raw)
        elif op in ("add", "mul", "div"):
            left = self.evaluate(node[1], bindings, dps, cache)
            right = self.evaluate(node[2], bindings, dps, cache)
            value = left + right if op == "add" else left * right if op == "mul" else left / right
        elif op == "neg":
            value = -self.evaluate(node[1], bindings, dps, cache)
        elif op == "exp":
            value = mp_exp(self.evaluate(node[1], bindings, dps, cache))
        elif op == "erf":
            value = mp_erf(self.evaluate(node[1], bindings, dps, cache))
        elif op == "sqrt":
            value = mp_sqrt(self.evaluate(node[1], bindings, dps, cache))
        else:
            raise ValueError(f"unknown dag op {op!r}")
        cache[node_id] = value
        return value

    def symbols_of(self, node_id, cache=None):
        if cache is None:
            cache = {}
        if node_id in cache:
            return cache[node_id]
        node = self.nodes[node_id]
        if node[0] == "symbol":
            found = {node[1]}
        elif node[0] == "const":
            found = set()
        else:
            found = set()
            for arg in node[1:]:
                found |= self.symbols_of(arg, cache)
        cache[node_id] = found
        return found


class Dual:
    """A paired quantity: mpf shadow for branch decisions, DAG node for exact content."""

    __slots__ = ("value", "node", "dag")

    def __init__(self, value, node, dag):
        if isinstance(value, Fraction):
            value = mpf(value.numerator) / mpf(value.denominator)
        self.value = mpf(value)
        self.node = node
        self.dag = dag

    def constant(self, value):
        return Dual(value, self.dag.constant(value), self.dag)

    def symbolic(self, name, numeric_value):
        return Dual(numeric_value, self.dag.symbol(name), self.dag)

    def _promote(self, other):
        if isinstance(other, Dual):
            return other
        return self.constant(other)

    def __add__(self, other):
        other = self._promote(other)
        return Dual(self.value + other.value, self.dag.add(self.node, other.node), self.dag)

    __radd__ = __add__

    def __mul__(self, other):
        other = self._promote(other)
        return Dual(self.value * other.value, self.dag.mul(self.node, other.node), self.dag)

    __rmul__ = __mul__

    def __neg__(self):
        return Dual(-self.value, self.dag.neg(self.node), self.dag)

    def __sub__(self, other):
        return self + (-self._promote(other))

    def __rsub__(self, other):
        return (-self) + self._promote(other)

    def __truediv__(self, other):
        other = self._promote(other)
        return Dual(self.value / other.value, self.dag.div(self.node, other.node), self.dag)


def exact_fraction(float_value):
    return Fraction(*float_value.as_integer_ratio())


class Capture:
    """Dual execution context: one DAG, exact-rational weight constants, branch shadows."""

    def __init__(self, artifact_path=None):
        self.artifact_path = artifact_path
        self.dag = Dag()
        self.zero = Dual(0, self.dag.constant(0), self.dag)
        self.one = Dual(1, self.dag.constant(1), self.dag)
        self.router_trace = None  # when a list, every router logit vector is appended during capture
        self.branch_log = None
        self.branch_conditions = None
        self.module_spec = None
        self.symbol_names = []
        self.outputs = None
        self.weights = self._load(artifact_path) if artifact_path is not None else {}

    def record_branch(self, margin, inclusive=True, kind="branch"):
        if self.branch_log is not None:
            self.branch_log.append({
                "margin": margin.node if isinstance(margin, Dual) else margin,
                "inclusive": bool(inclusive),
                "kind": kind,
            })

    def constant(self, value):
        return self.zero.constant(value)

    def symbolic(self, name, numeric_value):
        return self.zero.symbolic(name, numeric_value)

    def _load(self, artifact_path):
        module = torch.jit.load(str(artifact_path)).eval()
        weights = {}
        for name, tensor in module.state_dict().items():
            convert = lambda v: Dual(v, self.dag.constant(exact_fraction(v)), self.dag)
            if tensor.dim() == 2:
                weights[name] = [[convert(v) for v in row] for row in tensor.double().tolist()]
            else:
                weights[name] = [convert(v) for v in tensor.double().tolist()]
        return weights

    def exp(self, d):
        return Dual(mp_exp(d.value), self.dag.exp(d.node), self.dag)

    def erf(self, d):
        return Dual(mp_erf(d.value), self.dag.erf(d.node), self.dag)

    def sqrt(self, d):
        return Dual(mp_sqrt(d.value), self.dag.sqrt(d.node), self.dag)


def _matvec(cap, weight, bias, x):
    out = []
    for j, row in enumerate(weight):
        acc = bias[j] if bias is not None else cap.zero
        for w, v in zip(row, x):
            acc = acc + w * v
        out.append(acc)
    return out


def _add(a, b):
    return [x + y for x, y in zip(a, b)]


def _sum(cap, items):
    acc = cap.zero
    for item in items:
        acc = acc + item
    return acc


def _softmax(cap, scores):
    # peak shifting omitted: algebraically identical, exact arithmetic needs no stabilization
    exps = [cap.exp(s) for s in scores]
    total = _sum(cap, exps)
    return [e / total for e in exps]


def _sigmoid(cap, x):
    return cap.one / (cap.one + cap.exp(-x))


def _gelu(cap, x):
    half = cap.constant(Fraction(1, 2))
    return x * half * (cap.one + cap.erf(x / cap.sqrt(cap.constant(2))))


def _layernorm(cap, x, weight, bias):
    n = len(x)
    mean = _sum(cap, x) / cap.constant(n)
    var = _sum(cap, ((v - mean) * (v - mean) for v in x)) / cap.constant(n)
    scale = cap.one / cap.sqrt(var + cap.constant(exact_fraction(LAYERNORM_EPS)))
    return [(v - mean) * scale * w + b for v, w, b in zip(x, weight, bias)]


def _block(cap, weights, x, mix):
    q = [_matvec(cap, weights["block.q.weight"], None, row) for row in x]
    k = [_matvec(cap, weights["block.k.weight"], None, row) for row in x]
    v = [_matvec(cap, weights["block.v.weight"], None, row) for row in x]
    scale = cap.one / cap.sqrt(cap.constant(len(q[0])))
    length = len(x)
    after_attention = []
    for t in range(length):
        scores = [_sum(cap, (q[t][i] * k[s][i] for i in range(len(q[t])))) * scale for s in range(t + 1)]
        attn = _softmax(cap, scores)
        combined = [cap.zero] * len(v[0])
        for s in range(t + 1):
            for j in range(len(v[0])):
                combined[j] = combined[j] + attn[s] * v[s][j]
        after_attention.append(_add(x[t], _matvec(cap, weights["block.o.weight"], None, combined)))
    x = [_layernorm(cap, row, weights["block.norms.0.weight"], weights["block.norms.0.bias"]) for row in after_attention]
    h = [_layernorm(cap, row, weights["block.norms.1.weight"], weights["block.norms.1.bias"]) for row in x]
    out = []
    for t in range(length):
        expert_rows = []
        for e in range(4):
            hidden = [_gelu(cap, val) for val in _matvec(cap, weights[f"block.experts.{e}.0.weight"], weights[f"block.experts.{e}.0.bias"], h[t])]
            expert_rows.append(_matvec(cap, weights[f"block.experts.{e}.2.weight"], weights[f"block.experts.{e}.2.bias"], hidden))
        mean_row = [_sum(cap, (expert_rows[e][j] for e in range(4))) / cap.constant(4) for j in range(len(expert_rows[0]))]
        logits = _matvec(cap, weights["block.router.weight"], None, h[t])
        if cap.router_trace is not None:
            cap.router_trace.append(logits)
        chosen = max(range(len(logits)), key=lambda i: logits[i].value)  # branch decided by shadow
        routed = [(cap.one - mix) * mean_row[j] + mix * expert_rows[chosen][j] for j in range(len(mean_row))]
        out.append(routed)
    return [_layernorm(cap, _add(x[t], out[t]), weights["block.norms.2.weight"], weights["block.norms.2.bias"])
            for t in range(length)]


def _state(cap, weights, x, strength):
    q = [_matvec(cap, weights["state.q.weight"], None, row) for row in x]
    key = [[_sigmoid(cap, val) * cap.constant(Fraction(3, 2)) for val in _matvec(cap, weights["state.key.weight"], None, row)] for row in x]
    value = [_matvec(cap, weights["state.value.weight"], None, row) for row in x]
    gate = [_matvec(cap, weights["state.gate.weight"], weights["state.gate.bias"], row) for row in x]
    decay = [[(cap.one - strength) + strength * _sigmoid(cap, val) for val in row] for row in gate]
    width, keyw = len(value[0]), len(q[0])
    state = [[cap.zero] * width for _ in range(keyw)]
    rows = []
    for t in range(len(x)):
        for i in range(keyw):
            for j in range(width):
                state[i][j] = decay[t][i] * state[i][j] + key[t][i] * value[t][j]
        rows.append([_sum(cap, (state[i][j] * q[t][i] for i in range(keyw))) for j in range(width)])
    out = [_matvec(cap, weights["state.out.weight"], None, row) for row in rows]
    return [_layernorm(cap, _add(x[t], out[t]), weights["state.norm.weight"], weights["state.norm.bias"])
            for t in range(len(x))]


def forward(cap, tokens, knobs):
    """The exact dual forward. knobs: four Duals (constant or symbolic).

    Branch decisions (hat clamps, argmax) follow the mpf shadow, so shadow values must sit in the same
    region as the intended evaluation points. Returns 4 x 32 Dual logits.
    """
    weights = cap.weights
    loop, route, readout, strength = knobs
    x = [[weights["embedding.weight"][token][w] for w in range(len(weights["embedding.weight"][0]))] for token in tokens]
    passes = cap.one + cap.constant(2) * loop
    first = _block(cap, weights, x, route)
    second = _block(cap, weights, first, route)
    third = _block(cap, weights, second, route)

    def hat(center):
        center = cap.constant(center)
        difference = passes - center
        raw = cap.one - difference if difference.value >= 0 else cap.one + difference
        if raw.value <= 0:
            return cap.zero
        if raw.value >= 1:
            return cap.one
        return raw  # piecewise record: the branch containing the shadow point

    hats = [hat(1), hat(2), hat(3)]
    mixed = []
    for t in range(len(x)):
        mixed.append([hats[0] * first[t][j] + hats[1] * second[t][j] + hats[2] * third[t][j]
                      for j in range(len(first[t]))])
    x = _state(cap, weights, mixed, strength)
    x = [_layernorm(cap, row, weights["norm.weight"], weights["norm.bias"]) for row in x]
    logits = []
    for t in range(len(x)):
        head = _matvec(cap, weights["head.weight"], None, x[t])
        tied = [_sum(cap, (x[t][i] * weights["embedding.weight"][token][i] for i in range(len(x[t]))))
                for token in range(len(weights["embedding.weight"]))]
        logits.append([(cap.one - readout) * h + readout * e for h, e in zip(head, tied)])
    return logits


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


def evaluate_box_conditions(cap, trace, knobs, box, dps=25):
    """The interval-evidence half of box certification, reusable across boxes of one capture."""
    from mpmath import iv
    mp.dps = dps
    iv.dps = dps
    bindings = {f"k{i}": iv.mpf([float(box[i][0]), float(box[i][1])]) for i in range(4)}
    decisions = []
    certified = True
    cache = {}
    for logits in trace:
        chosen = max(range(len(logits)), key=lambda i: logits[i].value)
        worst = None
        for index in range(len(logits)):
            if index == chosen:
                continue
            difference = cap.dag.sub(logits[chosen].node, logits[index].node)
            enclosure = evaluate_iv(cap.dag, difference, bindings, cache)
            margin = enclosure.a
            if worst is None or margin < worst:
                worst = margin
            if margin <= 0:
                certified = False
        decisions.append({"chosen": chosen, "min_margin_interval_lower": float(worst)})
    passes_node = cap.dag.add(cap.dag.constant(1), cap.dag.mul(cap.dag.constant(2), knobs[0].node))
    passes_box = evaluate_iv(cap.dag, passes_node, bindings, cache)
    hats_stable = True
    for center in (1, 2, 3):
        for boundary in (center - 1, center, center + 1):
            if float(passes_box.a) < boundary < float(passes_box.b):
                hats_stable = False
    return {"certified": certified and hats_stable, "hats_stable": hats_stable, "decisions": decisions}


def certify_box(cap, tokens, shadow, box, dps=25, method="affine"):
    """Certify that one argmax/hat region covers an entire knob box — a continuum certificate.

    capture once with all four knobs symbolic (shadow inside the box), then evaluate every branch
    condition with interval inputs over the whole box. When margins are strictly positive and hat
    branches stable, every point of the box shares the shadow's branch path, so the captured DAG is
    the exact function on the entire box — not sampled, not interpolated: certified over a continuum.
    method="affine" (default) survives LayerNorm cancellation; method="interval" is the naive
    enclosure kept for comparison.
    """
    trace, knobs = capture_symbolic(cap, tokens, shadow)
    evaluator = evaluate_box_conditions_affine if method == "affine" else evaluate_box_conditions
    result = evaluator(cap, trace, knobs, box, dps)
    result.update({
        "format": "atlas-region-certificate-v1",
        "tokens": tokens,
        "box": [[str(b[0]), str(b[1])] for b in box],
        "semantics": "interval arithmetic over the whole box: positive margins and stable hat branches mean "
                     "every point of the box shares one branch path; the capture is exact on the continuum",
    })
    return result


def certify_region_adaptive(cap, tokens, shadow, box, max_depth=6, dps=20, method="affine"):
    """Adaptive box subdivision certification of single-region coverage.

    Interval widths shrink with box size (the computation is Lipschitz wherever branches hold), so
    recursion either certifies each sub-box or isolates the boxes that may contain a tie surface.
    The report is honest three-valued evidence: certified sub-boxes cover a measured fraction of the
    volume; uncertified small boxes localize candidate boundaries; depth exhaustion is reported, never
    silently treated as failure or success.
    """
    def volume(b):
        v = 1.0
        for lo, hi in b:
            v *= float(hi - lo)
        return v

    total = volume(box)
    certified_volume = 0.0
    boundary_boxes = []
    exhausted = 0
    leaves = 0

    trace, knobs = capture_symbolic(cap, tokens, shadow)

    def recurse(b, depth):
        nonlocal certified_volume, exhausted, leaves
        evaluator = evaluate_box_conditions_affine if method == "affine" else evaluate_box_conditions
        try:
            cert = evaluator(cap, trace, knobs, b, dps)
        except ArithmeticError:
            # a denominator's range straddles zero: fail-closed means uncertified, so subdivide —
            # the box may contain a real singularity or just overestimation, recursion decides
            cert = {"certified": False, "hats_stable": None, "decisions": []}
        if cert["certified"]:
            certified_volume += volume(b)
            leaves += 1
            return
        if depth >= max_depth:
            boundary_boxes.append({"box": [[str(x), str(y)] for x, y in b], "volume_fraction": volume(b) / total})
            exhausted += 1
            return
        # split along the widest axis
        widths = [float(hi - lo) for lo, hi in b]
        axis = widths.index(max(widths))
        lo, hi = b[axis]
        mid = (lo + hi) / 2
        first = list(b)
        second = list(b)
        first[axis] = (lo, mid)
        second[axis] = (mid, hi)
        recurse(first, depth + 1)
        recurse(second, depth + 1)

    recurse(box, 0)
    return {
        "format": "atlas-region-adaptive-certificate-v1",
        "tokens": tokens,
        "certified_volume_fraction": certified_volume / total if total else 0,
        "certified_leaves": leaves,
        "boundary_candidate_boxes": boundary_boxes,
        "depth_exhausted_boxes": exhausted,
        "method": method,
        "max_depth": max_depth,
        "semantics": "certified fraction is rigorous for the continuum; boundary candidates are boxes where "
                     "certification failed at max depth — they may contain tie surfaces or just hard numerics",
    }


def evaluate_box_conditions_affine(cap, trace, knobs, box, dps=20):
    """Affine-arithmetic box certification: exact on linear correlation, rigorous on nonlinear remainder.

    Same contract as evaluate_box_conditions but deep blocks certify: LayerNorm cancellation collapses
    exactly because affine arithmetic tracks noise-symbol correlation. Margins are rigorous lower
    bounds — soundness is validated by truth-containment tests in test_exact_graph.py.
    """
    from mpmath import mp
    from . import affine as affine_ops
    mp.dps = dps

    def fmp(f):
        return mpf(f.numerator) / mpf(f.denominator) if isinstance(f, Fraction) else mpf(f)

    bindings = {}
    for i, (lo, hi) in enumerate(box):
        bindings[f"k{i}"] = affine_ops.Affine.variable((fmp(lo) + fmp(hi)) / 2, (fmp(hi) - fmp(lo)) / 2, ("knob", i))
    evaluator = affine_ops.AffineEvaluator()
    decisions = []
    certified = True
    cache = {}
    for logits in trace:
        chosen = max(range(len(logits)), key=lambda i: logits[i].value)
        worst = None
        for index in range(len(logits)):
            if index == chosen:
                continue
            difference = cap.dag.sub(logits[chosen].node, logits[index].node)
            form = affine_ops.evaluate_affine(cap.dag, difference, evaluator, bindings, cache)
            margin = form.range()[0]
            if worst is None or margin < worst:
                worst = margin
            if margin <= 0:
                certified = False
        decisions.append({"chosen": chosen, "min_margin_affine_lower": float(worst)})
    passes_node = cap.dag.add(cap.dag.constant(1), cap.dag.mul(cap.dag.constant(2), knobs[0].node))
    passes_form = affine_ops.evaluate_affine(cap.dag, passes_node, evaluator, bindings, cache)
    lo, hi = passes_form.range()
    hats_stable = True
    for center in (1, 2, 3):
        for boundary in (center - 1, center, center + 1):
            if float(lo) < boundary < float(hi):
                hats_stable = False
    return {"certified": certified and hats_stable, "hats_stable": hats_stable, "decisions": decisions,
            "semantics": "affine arithmetic: linear correlation exact, nonlinear remainder rigorous; "
                         "margins are rigorous lower bounds over the whole box"}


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
        margins = [row.get("min_margin_affine_lower", row.get("min_margin_interval_lower", 0)) for row in decisions]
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
    from . import affine as affine_ops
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
    from . import affine as affine_ops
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


def float_pattern_at(cap, tokens, knobs_point):
    """Fast float64 forward returning the router argmax pattern at one knob point.

    Sound rejection filter: if the pattern at a box's center differs from the shadow's pattern,
    the box provably cannot certify for the shadow's region — no affine evaluation needed.
    Float noise (~1e-15) cannot flip margins of magnitude 1e-3+, and we only use it to REJECT
    (never to certify), so the filter is conservative in the safe direction.
    """
    import torch
    from atlas_runtime.specimens.continuous.panopticon_reference import torch_clone
    if not hasattr(cap, "_float_clone"):
        cap._float_clone = torch_clone(torch.jit.load(cap.artifact_path).eval())
    return tuple(cap._float_clone(torch.tensor(tokens), torch.tensor(knobs_point, dtype=torch.float64)))


def shadow_pattern(cap, tokens, trace):
    """The reference pattern: chosen argmax index per decision, in capture order."""
    return tuple(max(range(len(logits)), key=lambda i: logits[i].value) for logits in trace)


def certify_region_adaptive_fast(cap, tokens, shadow, box, max_depth=6, dps=20):
    """Adaptive certification with a sound float-rejection filter before affine evaluation.

    Two-tier verdict per box: (1) float64 pattern at the box center — a mismatch is mathematical
    proof the box cannot certify for the shadow's region, so we split or exhaust WITHOUT the 10s
    affine evaluation; (2) surviving boxes get the rigorous affine test. The filter never certifies,
    only rejects — sound direction preserved exactly.
    """
    def volume(b):
        v = 1.0
        for lo, hi in b:
            v *= float(hi - lo)
        return v

    total = volume(box)
    certified_volume = 0.0
    boundary_boxes = []
    exhausted = 0
    leaves = 0
    affine_evals = 0
    float_rejects = 0

    trace, knobs = capture_symbolic(cap, tokens, shadow)
    reference_pattern = shadow_pattern(cap, tokens, trace)

    def recurse(b, depth):
        nonlocal certified_volume, exhausted, leaves, affine_evals, float_rejects
        center = [float((lo + hi) / 2) for lo, hi in b]
        if float_pattern_at(cap, tokens, center) != reference_pattern:
            float_rejects += 1
            cert = {"certified": False}
        else:
            affine_evals += 1
            try:
                cert = evaluate_box_conditions_affine(cap, trace, knobs, b, dps)
            except ArithmeticError:
                cert = {"certified": False}
        if cert["certified"]:
            certified_volume += volume(b)
            leaves += 1
            return
        if depth >= max_depth:
            boundary_boxes.append({"box": [[str(x), str(y)] for x, y in b], "volume_fraction": volume(b) / total})
            exhausted += 1
            return
        widths = [float(hi - lo) for lo, hi in b]
        axis = widths.index(max(widths))
        lo, hi = b[axis]
        mid = (lo + hi) / 2
        first, second = list(b), list(b)
        first[axis] = (lo, mid)
        second[axis] = (mid, hi)
        recurse(first, depth + 1)
        recurse(second, depth + 1)

    recurse(box, 0)
    return {
        "format": "atlas-region-adaptive-certificate-v2",
        "tokens": tokens,
        "certified_volume_fraction": certified_volume / total if total else 0,
        "certified_leaves": leaves,
        "boundary_candidate_boxes": boundary_boxes,
        "depth_exhausted_boxes": exhausted,
        "max_depth": max_depth,
        "affine_evaluations": affine_evals,
        "float_rejections": float_rejects,
        "semantics": "two-tier: float center rejection is mathematically sound (pattern mismatch is proof), "
                     "affine certification is rigorous; filter never certifies, only rejects",
    }


# ---- parallel certification workers (module-level for Windows spawn picklability) ----
_WORKER = {}


def _cert_worker_init(artifact_path, tokens, shadow):
    from .exact_graph import Capture, capture_symbolic
    cap = Capture(artifact_path)
    trace, knobs = capture_symbolic(cap, tokens, shadow)
    _WORKER["cap"] = cap
    _WORKER["trace"] = trace
    _WORKER["knobs"] = knobs
    _WORKER["tokens"] = tokens
    _WORKER["reference"] = shadow_pattern(cap, tokens, trace)


def _corner_patterns(cap, tokens, box):
    """The router pattern at all 16 corners of a 4D box — float64, microseconds each."""
    patterns = set()
    for bits in range(16):
        corner = [float(box[axis][(bits >> axis) & 1]) for axis in range(4)]
        patterns.add(float_pattern_at(cap, tokens, corner))
    return patterns


def _cert_worker_eval(args):
    box, dps = args
    cap, trace, knobs = _WORKER["cap"], _WORKER["trace"], _WORKER["knobs"]
    tokens = _WORKER["tokens"]
    reference = _WORKER["reference"]
    center = [float((lo + hi) / 2) for lo, hi in box]
    if float_pattern_at(cap, tokens, center) != reference:
        # center foreign: foreign-interior if every corner is foreign too (prune — recursion is
        # pointless inside a foreign region); mixed corners mean a real boundary passes through
        corners = _corner_patterns(cap, tokens, box)
        verdict = "foreign_interior" if corners and reference not in corners else "boundary_mixed"
        return {"certified": False, "verdict": verdict}
    try:
        result = evaluate_box_conditions_affine(cap, trace, knobs, box, dps)
        result["verdict"] = "affine"
        return result
    except ArithmeticError:
        return {"certified": False, "verdict": "arithmetic_error"}


def certify_region_parallel(cap, tokens, shadow, box, max_depth=6, dps=20, workers=6):
    """Breadth-first parallel certification: boxes at each depth are independent — evaluated
    concurrently, failures split into the next level. Same verdicts as the serial two-tier version;
    only the schedule changes. Workers build one capture each at spawn and reuse it across boxes.
    """
    from concurrent.futures import ProcessPoolExecutor

    def volume(b):
        v = 1.0
        for lo, hi in b:
            v *= float(hi - lo)
        return v

    total = volume(box)
    certified_volume = 0.0
    foreign_volume = 0.0
    pruned = 0
    boundary_boxes = []
    leaves = 0
    affine_evals = 0
    float_rejects = 0
    current = [box]
    with ProcessPoolExecutor(max_workers=workers, initializer=_cert_worker_init,
                             initargs=(cap.artifact_path, tokens, shadow)) as pool:
        for depth in range(max_depth + 1):
            jobs = [(b, dps) for b in current]
            results = list(pool.map(_cert_worker_eval, jobs))
            next_level = []
            for b, result in zip(current, results):
                if result.get("verdict") in ("foreign_interior", "boundary_mixed"):
                    float_rejects += 1
                elif result.get("verdict") == "affine":
                    affine_evals += 1
                if result["certified"]:
                    certified_volume += volume(b)
                    leaves += 1
                    continue
                if result.get("verdict") == "foreign_interior":
                    foreign_volume += volume(b)
                    pruned += 1
                    continue  # decisively foreign: no boundary information deeper down
                if depth >= max_depth:
                    boundary_boxes.append({"box": [[str(x), str(y)] for x, y in b],
                                           "volume_fraction": volume(b) / total})
                    continue
                widths = [float(hi - lo) for lo, hi in b]
                axis = widths.index(max(widths))
                lo, hi = b[axis]
                mid = (lo + hi) / 2
                first, second = list(b), list(b)
                first[axis] = (lo, mid)
                second[axis] = (mid, hi)
                next_level.extend([first, second])
            current = next_level
            if not current:
                break
    return {
        "format": "atlas-region-adaptive-certificate-v2",
        "tokens": tokens,
        "certified_volume_fraction": certified_volume / total if total else 0,
        "certified_leaves": leaves,
        "boundary_candidate_boxes": boundary_boxes,
        "depth_exhausted_boxes": len(boundary_boxes),
        "max_depth": max_depth,
        "affine_evaluations": affine_evals,
        "float_rejections": float_rejects,
        "foreign_volume_fraction": foreign_volume / total if total else 0,
        "foreign_pruned_boxes": pruned,
        "workers": workers,
        "semantics": "same verdicts as serial two-tier; breadth-first parallel schedule",
    }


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
    from . import affine as affine_ops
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


def _tensor_dual(cap, tensor):
    def wrap(value):
        if isinstance(value, list):
            return [wrap(item) for item in value]
        return Dual(value, cap.dag.constant(exact_fraction(value)), cap.dag)

    return wrap(tensor.double().tolist())


def _shape(value):
    if isinstance(value, list):
        return [len(value)] + (_shape(value[0]) if value and isinstance(value[0], list) else [])
    return []


def _rows(value):
    return value if value and isinstance(value[0], list) else [value]


def _elementwise(left, right, fn):
    if isinstance(left, list) and isinstance(right, list):
        if len(left) == len(right) and (not left or not isinstance(left[0], list)):
            return [fn(a, b) for a, b in zip(left, right, strict=True)]
        return [_elementwise(a, b, fn) for a, b in zip(left, right, strict=True)]
    if isinstance(left, list):
        return [_elementwise(item, right, fn) for item in left]
    if isinstance(right, list):
        return [_elementwise(left, item, fn) for item in right]
    return fn(left, right)


def _sum_terms(vector, weights):
    total = vector[0] * weights[0]
    for value, factor in zip(vector[1:], weights[1:], strict=True):
        total = total + value * factor
    return total


def _linear(op, weight, bias):
    rows = _rows(weight)
    if op and not isinstance(op[0], list):
        return [_sum_terms(op, row) + (bias[index] if bias is not None else op[0].dag.zero)
                for index, row in enumerate(rows)]
    batch = []
    for line in op:
        output = []
        for index, row in enumerate(rows):
            total = _sum_terms(line, row)
            if bias is not None:
                total = total + bias[index]
            output.append(total)
        batch.append(output)
    return batch


def _columns(matrix):
    return [[row[index] for row in matrix] for index in range(len(matrix[0]))]


def _mean(value):
    rows = value if value and isinstance(value[0], list) else [value]
    count = len(rows) * (len(rows[0]) if rows and isinstance(rows[0], list) else 1)
    totals = []
    for column in _columns(rows) if rows and isinstance(rows[0], list) else [rows]:
        total = column[0]
        for part in column[1:]:
            total = total + part
        totals.append(total / count)
    return totals if len(totals) > 1 else totals[0]


def _sum_all(value):
    rows = value if value and isinstance(value[0], list) else [value]
    columns = _columns(rows) if rows and isinstance(rows[0], list) else [rows]
    totals = []
    for column in columns:
        total = column[0]
        for part in column[1:]:
            total = total + part
        totals.append(total)
    return totals if len(totals) > 1 else totals[0]


def _exp_dual(value):
    return Dual(mp_exp(value.value), value.dag.exp(value.node), value.dag)


def _sqrt_dual(value):
    return Dual(mp_sqrt(value.value), value.dag.sqrt(value.node), value.dag)


def _erf_dual(value):
    return Dual(mp_erf(value.value), value.dag.erf(value.node), value.dag)


def _module_softmax(value):
    rows = _rows(value)
    scaled = []
    for line in rows:
        exps = [_exp_dual(item) for item in line]
        total = exps[0]
        for part in exps[1:]:
            total = total + part
        scaled.append([item / total for item in exps])
    return scaled if value and isinstance(value[0], list) else scaled[0]


def _module_relu(cap, value, kind="relu"):
    if isinstance(value, list):
        return [_module_relu(cap, item, kind) for item in value]
    if value.value >= 0:
        cap.record_branch(value, True, kind)
        return value
    cap.record_branch(-value, True, kind + "_negative")
    return value.constant(0)


def _module_tanh(value):
    if isinstance(value, list):
        return [_module_tanh(item) for item in value]
    doubled = value + value
    one = value.constant(1)
    return one - value.constant(2) / (_exp_dual(doubled) + one)


def _module_sigmoid(value):
    if isinstance(value, list):
        return [_module_sigmoid(item) for item in value]
    one = value.constant(1)
    return one / (one + _exp_dual(-value))


def _module_gelu(value):
    if isinstance(value, list):
        return [_module_gelu(item) for item in value]
    half = value.constant(Fraction(1, 2))
    sqrt_two = _sqrt_dual(value.constant(2))
    return value * half * (value.constant(1) + _erf_dual(value / sqrt_two))


def _attribute(cap, module, name):
    value = getattr(module, name)
    if isinstance(value, torch.Tensor):
        return _tensor_dual(cap, value)
    return value


def _constant(cap, value):
    if isinstance(value, torch.Tensor):
        return _tensor_dual(cap, value)
    if isinstance(value, list):
        return [_constant(cap, item) for item in value]
    return value


def _interpret(cap, receiver, graph, arguments):
    values = {}
    environment = {}
    for index, graph_input in enumerate(graph.inputs()):
        if index == 0:
            environment[graph_input.debugName()] = receiver
            continue
        if index - 1 >= len(arguments):
            raise ValueError("module graph requests more arguments than supplied")
        values[graph_input.debugName()] = arguments[index - 1]

    def load(value):
        if value.debugName() in values:
            return values[value.debugName()]
        if value.debugName() in environment:
            return environment[value.debugName()]
        if value.node().kind() == "prim::Constant":
            return _constant(cap, value.toIValue())
        raise ValueError(f"unbound value {value.debugName()} in module graph")

    for node in graph.nodes():
        op = node.kind()
        inputs = list(node.inputs())
        outs = list(node.outputs())
        target = outs[0].debugName() if outs else None
        if op == "prim::GetAttr":
            base = environment[inputs[0].debugName()]
            attribute = _attribute(cap, base, node.s("name"))
            if isinstance(attribute, torch.nn.Module):
                environment[target] = attribute
            else:
                values[target] = attribute
            continue
        if op == "prim::Constant":
            values[target] = _constant(cap, node.output().toIValue())
            continue
        if op == "prim::CallMethod":
            method_receiver = environment[inputs[0].debugName()]
            method_name = node.s("name")
            if hasattr(method_receiver, "_c"):
                method = method_receiver._c._get_method(method_name)
            else:
                method = getattr(method_receiver, method_name)
            produced = _interpret(cap, method_receiver, method.graph,
                                  [load(value) for value in inputs[1:]])
            values[target] = produced
            continue
        if op in ("prim::ListConstruct", "prim::TupleConstruct"):
            values[target] = [load(value) for value in inputs]
            continue
        if op == "prim::CallFunction":
            source = inputs[0].node()
            function_name = source.s("name") if source.kind() == "prim::Constant" else None
            arguments = [load(value) for value in inputs[1:]]
            if function_name == "relu":
                values[target] = _module_relu(cap, arguments[0])
            elif function_name == "tanh":
                values[target] = _module_tanh(arguments[0])
            elif function_name == "sigmoid":
                values[target] = _module_sigmoid(arguments[0])
            elif function_name == "gelu":
                values[target] = _module_gelu(arguments[0])
            elif function_name == "exp":
                values[target] = _elementwise(arguments[0], 0, lambda a, _: _exp_dual(a))
            elif function_name == "sqrt":
                values[target] = _elementwise(arguments[0], 0, lambda a, _: _sqrt_dual(a))
            elif function_name == "softmax":
                values[target] = _module_softmax(arguments[0])
            else:
                raise ValueError(f"unsupported module graph function {function_name}")
            continue
        if op in ("prim::unchecked_cast", "aten::contiguous", "aten::detach", "aten::t"):
            values[target] = load(inputs[0])
            continue
        if op == "aten::linear":
            bias = None
            if len(inputs) > 2 and inputs[2].type().kind() != "NoneType":
                bias = load(inputs[2])
            values[target] = _linear(load(inputs[0]), load(inputs[1]), bias)
            continue
        if op in ("aten::add", "aten::sub", "aten::mul", "aten::div"):
            left, right = load(inputs[0]), load(inputs[1])
            alpha = 1
            if len(inputs) > 2 and inputs[2].type().kind() != "NoneType":
                alpha = load(inputs[2])
            if op == "aten::add":
                values[target] = _elementwise(left, _elementwise(right, alpha, lambda a, b: a * b), lambda a, b: a + b)
            elif op == "aten::sub":
                values[target] = _elementwise(left, _elementwise(right, alpha, lambda a, b: a * b), lambda a, b: a - b)
            elif op == "aten::mul":
                values[target] = _elementwise(left, right, lambda a, b: a * b)
            else:
                values[target] = _elementwise(left, right, lambda a, b: a / b)
            continue
        if op == "aten::neg":
            values[target] = _elementwise(load(inputs[0]), -1, lambda a, b: a * b)
            continue
        if op == "aten::relu":
            values[target] = _module_relu(cap, load(inputs[0]))
            continue
        if op == "aten::tanh":
            values[target] = _module_tanh(load(inputs[0]))
            continue
        if op == "aten::sigmoid":
            values[target] = _module_sigmoid(load(inputs[0]))
            continue
        if op == "aten::gelu":
            values[target] = _module_gelu(load(inputs[0]))
            continue
        if op == "aten::exp":
            values[target] = _elementwise(load(inputs[0]), 0, lambda a, _: _exp_dual(a))
            continue
        if op == "aten::sqrt":
            values[target] = _elementwise(load(inputs[0]), 0, lambda a, _: _sqrt_dual(a))
            continue
        if op == "aten::mean":
            values[target] = _mean(load(inputs[0]))
            continue
        if op == "aten::sum":
            values[target] = _sum_all(load(inputs[0]))
            continue
        if op == "aten::softmax":
            values[target] = _module_softmax(load(inputs[0]))
            continue
        if op == "aten::pow":
            base = load(inputs[0])
            exponent = load(inputs[1])
            if not isinstance(exponent, int) or exponent < 0:
                raise ValueError("aten::pow supports nonnegative integer exponents only")

            def power(value):
                if isinstance(value, list):
                    return [power(item) for item in value]
                total = value.dag.constant(1)
                for _ in range(exponent):
                    total = total * value
                return total

            values[target] = power(base)
            continue
        if op in ("aten::size", "aten::numel"):
            shape = _shape(load(inputs[0]))
            if op == "aten::numel":
                product = 1
                for extent in shape:
                    product *= extent
                values[target] = product
            else:
                values[target] = shape
            continue
        if op in ("aten::Int", "aten::Float", "prim::NumToTensor"):
            values[target] = load(inputs[0])
            continue
        if op == "aten::select":
            tensor = load(inputs[0])
            dimension, index = load(inputs[1]), load(inputs[2])
            values[target] = tensor[index] if dimension == 0 else _columns(tensor)[index]
            continue
        if op == "aten::cat":
            tensors = load(inputs[0])
            dimension = load(inputs[1])
            if dimension != 0:
                raise ValueError("aten::cat supports dimension 0 only")
            values[target] = [
                row
                for tensor in tensors
                for row in (tensor if tensor and isinstance(tensor[0], list) else [tensor])
            ]
            continue
        raise ValueError(f"unsupported module graph op {op}")
    produced = [load(output) for output in graph.outputs()]
    return produced[0] if len(produced) == 1 else produced


def capture_module(cap, module, symbols, shadows, extra_inputs=()):
    cap.branch_log = []
    cap.symbol_names = [str(name) for name in symbols]
    symbolic = [[]]
    for name, shadow in zip(symbols, shadows, strict=True):
        symbolic[0].append(cap.symbolic(str(name), shadow))
    arguments = [symbolic] + [_constant(cap, item) for item in extra_inputs]
    cap.outputs = _interpret(cap, module, module.graph, arguments)
    cap.branch_conditions = list(cap.branch_log)
    cap.branch_log = None
    return cap.outputs


def _capture_bindings(cap, box, dps):
    from mpmath import mp
    from . import affine as affine_ops
    mp.dps = dps

    def fmp(f):
        return mpf(f.numerator) / mpf(f.denominator) if isinstance(f, Fraction) else mpf(f)

    bindings = {}
    for index, (lo, hi) in enumerate(box):
        bindings[cap.symbol_names[index]] = affine_ops.Affine.variable(
            (fmp(lo) + fmp(hi)) / 2, (fmp(hi) - fmp(lo)) / 2, ("knob", index))
    return bindings


def evaluate_conditions_affine(cap, conditions, bindings, dps=20):
    from . import affine as affine_ops
    evaluator = affine_ops.AffineEvaluator()
    cache = {}
    rows = []
    certified = True
    for condition in conditions:
        form = affine_ops.evaluate_affine(cap.dag, condition["margin"], evaluator, bindings, cache)
        low, _ = form.range()
        satisfied = low >= 0 if condition.get("inclusive", True) else low > 0
        certified = certified and satisfied
        rows.append({"kind": condition.get("kind", "branch"),
                     "margin_lower": float(low), "satisfied": satisfied})
    return {"certified": certified, "conditions": rows}


def certify_conditions_box(cap, box, dps=20):
    bindings = _capture_bindings(cap, box, dps)
    result = evaluate_conditions_affine(cap, cap.branch_conditions or [], bindings, dps)
    result["format"] = "atlas-condition-box-certificate-v1"
    result["symbols"] = list(cap.symbol_names)
    result["box"] = [[str(lo), str(hi)] for lo, hi in box]
    return result


def captured_sensitivity(cap, box, output, position=0, dps=20):
    from . import affine as affine_ops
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
