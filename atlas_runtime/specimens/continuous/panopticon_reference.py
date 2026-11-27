"""High-precision reference forward for the graded fictional architecture, independent of torch.

The dossier of a total specimen needs truth that does not come from the same float64 chain Atlas
measures through. This module re-implements the exact mechanism of `examples/graded_architectures.py`
in mpmath arithmetic at configurable precision. Every weight converts from float64 to mpf exactly
(binary rationals are a subset of the mpf representation), so the values computed here are the true
real-valued function of the declared weights, up to a working precision far below the float64 ulp.
The gap between a torch float64 measurement and this reference is therefore the numerical error of
the measurement chain itself — a quantity neither side can produce alone.

Nothing here is Atlas code and no Atlas component imports it; it is constructor-side equipment.
"""

import json

import torch
from mpmath import mp, mpf, exp, erf, sqrt

LAYERNORM_EPS = 1e-5  # torch.nn.LayerNorm default, used by every norm in the architecture


def _matrix(tensor):
    return [[mpf(v) for v in row] for row in tensor.double().tolist()]


def _vector(tensor):
    return [mpf(v) for v in tensor.double().tolist()]


def load_weights(artifact_path):
    """Exact mpf copy of every parameter of a graded TorchScript artifact."""
    module = torch.jit.load(str(artifact_path)).eval()
    state = module.state_dict()
    weights = {}
    for name, tensor in state.items():
        weights[name] = _matrix(tensor) if tensor.dim() == 2 else _vector(tensor)
    return weights


def _matvec(weight, bias, x):
    out = []
    for j, row in enumerate(weight):
        acc = mpf(0) if bias is None else bias[j]
        for w, v in zip(row, x):
            acc += w * v
        out.append(acc)
    return out


def _add(a, b):
    return [x + y for x, y in zip(a, b)]


def _scale(a, s):
    return [x * s for x in a]


def _mix(a, b, t):
    return [(1 - t) * x + t * y for x, y in zip(a, b)]


def _softmax(scores):
    peak = max(scores)
    exps = [exp(s - peak) for s in scores]
    total = sum(exps)
    return [e / total for e in exps]


def _sigmoid(x):
    return 1 / (1 + exp(-x))


def _gelu(x):
    return x * mpf("0.5") * (1 + erf(x / sqrt(mpf(2))))


def _layernorm(x, weight, bias):
    mean = sum(x) / len(x)
    var = sum((v - mean) ** 2 for v in x) / len(x)
    scale = 1 / sqrt(var + mpf(LAYERNORM_EPS))
    return [(v - mean) * scale * w + b for v, w, b in zip(x, weight, bias)]


def _block(weights, x, mix):
    """One pass of causal attention and routed experts, matching GradedBlock.forward exactly."""
    q = [_matvec(weights["block.q.weight"], None, row) for row in x]
    k = [_matvec(weights["block.k.weight"], None, row) for row in x]
    v = [_matvec(weights["block.v.weight"], None, row) for row in x]
    scale = mpf(len(q[0])) ** mpf("-0.5")
    length = len(x)
    after_attention = []
    for t in range(length):
        scores = [sum(q[t][i] * k[s][i] for i in range(len(q[t]))) * scale for s in range(t + 1)]
        attn = _softmax(scores)
        combined = [mpf(0)] * len(v[0])
        for s in range(t + 1):
            for j in range(len(v[0])):
                combined[j] += attn[s] * v[s][j]
        after_attention.append(_add(x[t], _matvec(weights["block.o.weight"], None, combined)))
    x = [_layernorm(row, weights["block.norms.0.weight"], weights["block.norms.0.bias"]) for row in after_attention]
    h = [_layernorm(row, weights["block.norms.1.weight"], weights["block.norms.1.bias"]) for row in x]
    out = []
    for t in range(length):
        expert_rows = []
        for e in range(4):
            hidden = [_gelu(v) for v in _matvec(weights[f"block.experts.{e}.0.weight"], weights[f"block.experts.{e}.0.bias"], h[t])]
            expert_rows.append(_matvec(weights[f"block.experts.{e}.2.weight"], weights[f"block.experts.{e}.2.bias"], hidden))
        mean_row = [sum(expert_rows[e][j] for e in range(4)) / 4 for j in range(len(expert_rows[0]))]
        logits = _matvec(weights["block.router.weight"], None, h[t])
        chosen = max(range(len(logits)), key=lambda i: logits[i])
        routed = [(1 - mix) * mean_row[j] + mix * expert_rows[chosen][j] for j in range(len(mean_row))]
        out.append(routed)
    return [_layernorm(_add(x[t], out[t]), weights["block.norms.2.weight"], weights["block.norms.2.bias"])
            for t in range(length)]


def _state(weights, x, strength):
    """The gated linear recurrence, matching GradedRecurrence.forward exactly."""
    q = [_matvec(weights["state.q.weight"], None, row) for row in x]
    key = [[_sigmoid(v) * mpf("1.5") for v in _matvec(weights["state.key.weight"], None, row)] for row in x]
    value = [_matvec(weights["state.value.weight"], None, row) for row in x]
    gate = [_matvec(weights["state.gate.weight"], weights["state.gate.bias"], row) for row in x]
    decay = [[(1 - strength) + strength * _sigmoid(v) for v in row] for row in gate]
    width, keyw = len(value[0]), len(q[0])
    state = [[mpf(0)] * width for _ in range(keyw)]
    rows = []
    for t in range(len(x)):
        for i in range(keyw):
            for j in range(width):
                state[i][j] = decay[t][i] * state[i][j] + key[t][i] * value[t][j]
        rows.append([sum(state[i][j] * q[t][i] for i in range(keyw)) for j in range(width)])
    out = [_matvec(weights["state.out.weight"], None, row) for row in rows]
    return [_layernorm(_add(x[t], out[t]), weights["state.norm.weight"], weights["state.norm.bias"])
            for t in range(len(x))]


def forward(weights, tokens, knobs):
    """The full GradedDecoder forward at mpf precision. tokens: list of 4 ints, knobs: list of 4 floats in [0,1]."""
    loop, route, readout, strength = [mpf(v) for v in knobs]
    x = [[weights["embedding.weight"][token][w] for w in range(len(weights["embedding.weight"][0]))] for token in tokens]
    passes = 1 + 2 * loop
    first = _block(weights, x, route)
    second = _block(weights, first, route)
    third = _block(weights, second, route)

    def hat(center):
        return min(max(1 - abs(passes - center), mpf(0)), mpf(1))

    hats = [hat(1), hat(2), hat(3)]
    mixed = []
    for t in range(len(x)):
        mixed.append([hats[0] * first[t][j] + hats[1] * second[t][j] + hats[2] * third[t][j]
                      for j in range(len(first[t]))])
    x = _state(weights, mixed, strength)
    x = [_layernorm(row, weights["norm.weight"], weights["norm.bias"]) for row in x]
    logits = []
    for t in range(len(x)):
        head = _matvec(weights["head.weight"], None, x[t])
        tied = [sum(x[t][i] * weights["embedding.weight"][token][i] for i in range(len(x[t])))
                for token in range(len(weights["embedding.weight"]))]
        logits.append([(1 - readout) * h + readout * e for h, e in zip(head, tied)])
    return logits


def flatten(logits):
    return [v for row in logits for v in row]


def torch_clone(module, with_logits=False):
    """A float64 torch clone of the graded decoder that also reports router argmax decisions."""
    state = {name: tensor.double() for name, tensor in module.state_dict().items()}
    import torch.nn.functional as F

    def matvec(weight, x, bias=None):
        return x @ state[weight].t() + (state[bias] if bias else 0)

    def block(x, mix, decisions):
        q = x @ state["block.q.weight"].t()
        k = x @ state["block.k.weight"].t()
        v = x @ state["block.v.weight"].t()
        scale = q.shape[-1] ** -0.5
        length = x.shape[0]
        rows = []
        for t in range(length):
            scores = (q[t] @ k[: t + 1].t()) * scale
            attn = torch.softmax(scores, dim=-1)
            combined = attn @ v[: t + 1]
            rows.append(x[t] + combined @ state["block.o.weight"].t())
        x2 = torch.stack(rows)
        x2 = F.layer_norm(x2, (x2.shape[-1],), state["block.norms.0.weight"], state["block.norms.0.bias"])
        h = F.layer_norm(x2, (x2.shape[-1],), state["block.norms.1.weight"], state["block.norms.1.bias"])
        out = []
        for t in range(length):
            experts = []
            for e in range(4):
                hidden = F.gelu(matvec(f"block.experts.{e}.0.weight", h[t], f"block.experts.{e}.0.bias"))
                experts.append(matvec(f"block.experts.{e}.2.weight", hidden, f"block.experts.{e}.2.bias"))
            mean_row = torch.stack(experts).mean(dim=0)
            logits = h[t] @ state["block.router.weight"].t()
            chosen = int(torch.argmax(logits))
            decisions.append(chosen)
            out.append((1 - mix) * mean_row + mix * experts[chosen])
        x3 = x2 + torch.stack(out)
        return F.layer_norm(x3, (x3.shape[-1],), state["block.norms.2.weight"], state["block.norms.2.bias"])

    def forward_clone(tokens, knobs):
        loop, route, readout, strength = knobs
        x = state["embedding.weight"][torch.tensor(tokens)]
        passes = 1 + 2 * loop
        decisions = []
        first = block(x, route, decisions)
        second = block(first, route, decisions)
        third = block(second, route, decisions)
        hats = [min(max(1 - abs(passes - center), 0.0), 1.0) for center in (1, 2, 3)]
        mixed = hats[0] * first + hats[1] * second + hats[2] * third
        q = mixed @ state["state.q.weight"].t()
        key = torch.sigmoid(mixed @ state["state.key.weight"].t()) * 1.5
        value = mixed @ state["state.value.weight"].t()
        gate = matvec("state.gate.weight", mixed, "state.gate.bias")
        decay = (1 - strength) + strength * torch.sigmoid(gate)
        keyw, width = q.shape[-1], value.shape[-1]
        state_matrix = torch.zeros(keyw, width, dtype=torch.float64)
        rows = []
        for t in range(len(tokens)):
            state_matrix = decay[t].unsqueeze(-1) * state_matrix + key[t].unsqueeze(-1) * value[t].unsqueeze(0)
            rows.append((state_matrix * q[t].unsqueeze(-1)).sum(dim=0))
        out = torch.stack(rows) @ state["state.out.weight"].t()
        x4 = mixed + out
        x4 = F.layer_norm(x4, (x4.shape[-1],), state["state.norm.weight"], state["state.norm.bias"])
        x4 = F.layer_norm(x4, (x4.shape[-1],), state["norm.weight"], state["norm.bias"])
        if with_logits:
            head = x4 @ state["head.weight"].t()
            tied = x4 @ state["embedding.weight"].t()
            logits = (1 - readout) * head + readout * tied
            return decisions, logits
        return decisions

    return forward_clone


def validate(artifact_path, probes, dps=40):
    """Compare torch float64 against this reference: the differences must look like float64 rounding."""
    mp.dps = dps
    weights = load_weights(artifact_path)
    module = torch.jit.load(str(artifact_path)).eval()
    rows = []
    with torch.inference_mode():
        for tokens, knobs in probes:
            ids = torch.tensor([tokens])
            setting = torch.tensor([knobs], dtype=torch.float64)
            measured = module(ids, setting).reshape(len(tokens), -1).double().tolist()
            reference = [[float(v) for v in row] for row in forward(weights, tokens, knobs)]
            gap = max(abs(a - b) for row_a, row_b in zip(measured, reference) for a, b in zip(row_a, row_b))
            rows.append(dict(tokens=list(tokens), knobs=list(knobs), max_abs_gap=gap))
    return rows


if __name__ == "__main__":
    import sys
    import time
    artifact = sys.argv[1] if len(sys.argv) > 1 else "work/graded-architectures-20261125/models/graded_trained_300.artifact"
    sample = [([5, 11, 23, 7], [0.0, 0.0, 0.0, 0.0]), ([5, 11, 23, 7], [1.0, 1.0, 1.0, 1.0]),
              ([31, 0, 16, 3], [0.37, 0.61, 0.5, 0.22]), ([2, 9, 14, 28], [1.0, 0.0, 0.5, 1.0])]
    started = time.time()
    report = validate(artifact, sample)
    print(json.dumps(dict(elapsed_s=round(time.time() - started, 2), probes=len(sample),
                          worst=max(r["max_abs_gap"] for r in report), rows=report), indent=2))
