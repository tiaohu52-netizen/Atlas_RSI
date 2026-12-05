"""Multi-token prediction surface on an independently pretrained checkpoint (TinyStories-1M).

Extends the architecture-surfaces MTP leg from seeded constructed weights to a real
pretrained checkpoint. Measurable question: how much do successive predicted tokens
depend on each other? Single-token prediction assumes independence across positions;
multi-token prediction captures the joint. We measure exactly over the truncated tree:

  1. mutual information I(x1; x2) between adjacent positions
  2. total variation between exact joint and independent product of marginals
  3. entropy decomposition: joint entropy vs sum of marginals

All quantities exact given the model's float conditionals (same precision contract as
the continuation validation — float measurement, exact aggregation, residual tracked).
"""

import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

import torch


def _atlas_work() -> Path:
    value = os.environ.get("ATLAS_WORK")
    if not value:
        raise RuntimeError("ATLAS_WORK must point at the workspace artifact directory")
    return Path(value)

WORK = _atlas_work()


def step_distribution(model, ids):
    with torch.no_grad():
        logits = model(ids).logits[0, -1]
    return torch.softmax(logits.float(), dim=-1)


def enumerate_tree(model, prompt_ids, horizon, top_k):
    frontier = [(list(prompt_ids), [], 1.0)]
    for depth in range(horizon):
        nxt = []
        for ids, seq, prob in frontier:
            dist = step_distribution(model, torch.tensor([ids]))
            top = torch.topk(dist, top_k)
            for p, idx in zip(top.values.tolist(), top.indices.tolist()):
                nxt.append((ids + [idx], seq + [idx], prob * p))
        frontier = nxt
    return frontier


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained("roneneldan/TinyStories-1M")
    model = AutoModelForCausalLM.from_pretrained("roneneldan/TinyStories-1M")
    model.eval()

    horizon, top_k = 2, 50
    prompt = "Once upon a time"
    ids = tok(prompt, return_tensors="pt").input_ids[0].tolist()

    frontier = enumerate_tree(model, ids, horizon, top_k)
    total_mass = sum(p for _, _, p in frontier)

    # joint over covered tree, normalized within covered mass (honest conditioning)
    joint = defaultdict(float)
    marg1, marg2 = defaultdict(float), defaultdict(float)
    for _, seq, prob in frontier:
        pc = prob / total_mass
        joint[(seq[0], seq[1])] += pc
        marg1[seq[0]] += pc
        marg2[seq[1]] += pc

    def h(dist):
        return -sum(p * math.log2(p) for p in dist.values() if p > 0)

    h_joint = h(joint)
    h1, h2 = h(marg1), h(marg2)
    mi = h1 + h2 - h_joint

    # total variation joint vs independent product
    tv = 0.0
    keys = set(joint) | {(a, b) for a in marg1 for b in marg2}
    for (a, b) in keys:
        tv += abs(joint.get((a, b), 0.0) - marg1.get(a, 0.0) * marg2.get(b, 0.0))
    tv /= 2

    # strongest dependence witness
    witnesses = sorted(keys, key=lambda k: abs(joint.get(k, 0.0) - marg1.get(k[0], 0) * marg2.get(k[1], 0)), reverse=True)
    top_wit = []
    for (a, b) in witnesses[:3]:
        ind = marg1.get(a, 0) * marg2.get(b, 0)
        top_wit.append({
            "pair": [tok.decode([a]), tok.decode([b])],
            "joint": joint.get((a, b), 0.0), "independent": ind,
            "lift": (joint.get((a, b), 0.0) / ind) if ind > 0 else None})

    result = {
        "checkpoint": "roneneldan/TinyStories-1M (independently pretrained — not constructed)",
        "horizon": horizon, "top_k": top_k, "covered_mass": total_mass,
        "mutual_information_bits": mi,
        "total_variation_vs_independence": tv,
        "entropy": {"joint": h_joint, "marginal1": h1, "marginal2": h2,
                    "sum_marginals": h1 + h2, "coupling_deficit": h1 + h2 - h_joint},
        "top_dependence_witnesses": top_wit,
        "semantics": "exact aggregation over truncated tree conditioned on covered mass; "
                     "residual tracked; float measurement exact-given-conditionals",
    }
    with open(WORK / "panopticon-20261125" / "mtp-surface-tinystories.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: v for k, v in result.items() if k != "top_dependence_witnesses"}, indent=2, ensure_ascii=False))
    print("witnesses:", json.dumps(top_wit, ensure_ascii=False))


if __name__ == "__main__":
    main()
