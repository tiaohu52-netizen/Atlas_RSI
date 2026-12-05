"""RSI campaign layer on REAL weights: scaled-edit veto geometry on TinyStories-1M.

Smallest honest unit of the recalibration campaign applied to a real pretrained
checkpoint: construct a low-rank direction edit targeting a behavior, apply a ladder of
scales, measure fit drift (target behavior), guard drift (unrelated behavior), and
exercise the veto geometry with real readings — the same predicates as the specimen
campaign, but now every number comes from real forward passes on real weights.

Question: does the specimen-derived veto geometry (drift/gap thresholds) discriminate
useful scales from destructive ones on a real model?
"""

import json
import os
from pathlib import Path

import torch


def _atlas_work() -> Path:
    value = os.environ.get("ATLAS_WORK")
    if not value:
        raise RuntimeError("ATLAS_WORK must point at the workspace artifact directory")
    return Path(value)

WORK = _atlas_work()


def logprob(model, ids, target_pos, target_token):
    with torch.no_grad():
        logits = model(ids).logits[0, target_pos - 1]
    lp = torch.log_softmax(logits.float(), dim=-1)
    return lp[target_token].item()


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained("roneneldan/TinyStories-1M")
    model = AutoModelForCausalLM.from_pretrained("roneneldan/TinyStories-1M")
    model.eval()

    # fit task: after "Once upon a time there was a", the token " little" should rise
    fit_prompt = tok("Once upon a time there was a", return_tensors="pt").input_ids
    fit_token = tok(" little").input_ids[0]
    # guard task: unrelated continuation behavior — "The dog ran to the" → " park"-ish distribution
    guard_prompts = [tok(p, return_tensors="pt").input_ids for p in
                     ["The dog ran to the", "She opened the", "He saw a big"]]

    def measure():
        fit_lp = logprob(model, fit_prompt, fit_prompt.shape[1], fit_token)
        # guard drift: total variation of next-token distribution on guard prompts
        tvs = []
        for gp in guard_prompts:
            with torch.no_grad():
                logits = model(gp).logits[0, -1]
            tvs.append(torch.softmax(logits.float(), dim=-1))
        return fit_lp, tvs

    base_fit, base_guard_dists = measure()

    # target layer: first MLP projection — construct low-rank edit direction
    layer = model.transformer.h[0].mlp.c_fc
    W = layer.weight.data  # [4*d_model, d_model] or similar
    torch.manual_seed(0)
    # direction: amplify the feature direction most active for the fit prompt
    with torch.no_grad():
        captured = []
        def hook(mod, inp, out):
            captured.append(inp[0][0, -1].detach().clone())
        h = layer.register_forward_hook(hook)
        model(fit_prompt)
        h.remove()
    acts = captured[0]
    direction = torch.outer(torch.ones(W.shape[0]) / W.shape[0] ** 0.5, acts / acts.norm())
    direction = direction / direction.norm()

    results = []
    for scale in [0.0, 0.5, 1.0, 2.0, 4.0, 8.0]:
        if scale > 0:
            layer.weight.data = W + scale * 0.01 * direction.to(W.dtype)
        else:
            layer.weight.data = W.clone()
        fit_lp, guard_dists = measure()
        drift = fit_lp - base_fit
        guard_tv = max(float((g - bg).abs().sum() / 2) for g, bg in zip(guard_dists, base_guard_dists))
        results.append({"scale": scale, "fit_drift_nats": drift, "guard_max_tv": guard_tv})
        print(f"scale {scale}: fit drift {drift:+.4f} nats, guard max TV {guard_tv:.5f}", flush=True)

    layer.weight.data = W  # restore

    # veto geometry with real readings: sweep veto thresholds, show the accept frontier
    frontier = []
    for drift_limit in [0.05, 0.1, 0.2, 0.5]:
        accepted = [r for r in results if r["guard_max_tv"] <= drift_limit and r["fit_drift_nats"] > 0.1]
        frontier.append({"guard_tv_limit": drift_limit,
                         "accepted_scales": [r["scale"] for r in accepted],
                         "best_fit_drift": max((r["fit_drift_nats"] for r in accepted), default=None)})

    out = {"checkpoint": "roneneldan/TinyStories-1M", "edit": {"layer": "transformer.h[0].mlp.c_fc",
           "direction": "activation-aligned rank-1", "unit": "0.01 × scale"},
           "measurements": results, "veto_frontier": frontier,
           "semantics": "real weights, real forwards; veto geometry identical to specimen campaign predicates"}
    with open(WORK / "panopticon-20261125" / "rsi-real-edit-tinystories.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("frontier:", json.dumps(frontier))


if __name__ == "__main__":
    main()
