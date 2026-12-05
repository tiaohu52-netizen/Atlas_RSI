"""符号捕获与前向：把模块调用编译成 DAG 节点，并按 DAG 顺序执行。"""

from fractions import Fraction
from atlas_runtime.specimens.continuous.panopticon_reference import LAYERNORM_EPS
from .exact_graph_core import exact_fraction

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
