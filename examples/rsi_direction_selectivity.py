"""Direction selectivity comparison on real weights — the core RSI campaign question.

The first real-edit experiment showed fit drift and guard damage scaling together for a
naive activation-aligned direction (selectivity ~0.5). The campaign's veto geometry is
only useful if it can DISCRIMINATE good directions from bad ones. Test three direction
types on real weights:
  1. random
  2. activation-aligned (naive)
  3. guard-orthogonalized: activation-aligned but projected orthogonal to guard-prompt
     activations — the campaign hypothesis is this should dominate
Selectivity = fit drift / guard TV at matched scale. Exact measurements, real weights.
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


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained("roneneldan/TinyStories-1M")
    model = AutoModelForCausalLM.from_pretrained("roneneldan/TinyStories-1M")
    model.eval()

    fit_prompt = tok("Once upon a time there was a", return_tensors="pt").input_ids
    fit_token = tok(" little").input_ids[0]
    guard_prompts = [tok(p, return_tensors="pt").input_ids for p in
                     ["The dog ran to the", "She opened the", "He saw a big"]]

    layer = model.transformer.h[0].mlp.c_fc
    W = layer.weight.data.clone()

    def capture_acts(prompt):
        captured = []
        def hook(mod, inp, out):
            captured.append(inp[0][0, -1].detach().clone())
        h = layer.register_forward_hook(hook)
        with torch.no_grad():
            model(prompt)
        h.remove()
        return captured[0]

    fit_act = capture_acts(fit_prompt)
    guard_acts = [capture_acts(gp) for gp in guard_prompts]

    def guard_tv_max():
        tvs = []
        for gp in guard_prompts:
            with torch.no_grad():
                logits = model(gp).logits[0, -1]
            tvs.append(torch.softmax(logits.float(), dim=-1))
        return tvs

    def fit_lp():
        with torch.no_grad():
            logits = model(fit_prompt).logits[0, -1]
        return torch.log_softmax(logits.float(), dim=-1)[fit_token].item()

    base_fit = fit_lp()
    base_guards = guard_tv_max()

    # directions in input-activation space, lifted to weight space via uniform output rows
    d_in = fit_act / fit_act.norm()
    torch.manual_seed(0)
    d_rand = torch.randn_like(d_in); d_rand = d_rand / d_rand.norm()
    # guard-orthogonalized: subtract projections onto guard activations
    d_sel = d_in.clone()
    G = torch.stack([g / g.norm() for g in guard_acts])
    for g in G:
        d_sel = d_sel - (d_sel @ g) * g
    d_sel = d_sel / d_sel.norm()

    out_rows = torch.ones(W.shape[0]) / W.shape[0] ** 0.5
    directions = {}
    for name, d in [("random", d_rand), ("aligned", d_in), ("guard_orthogonalized", d_sel)]:
        w_dir = torch.outer(out_rows, d)
        directions[name] = w_dir / w_dir.norm()

    results = {}
    scale = 4.0 * 0.01
    for name, wdir in directions.items():
        layer.weight.data = W + scale * wdir.to(W.dtype)
        drift = fit_lp() - base_fit
        gtv = max(float((g - bg).abs().sum() / 2) for g, bg in zip(guard_tv_max(), base_guards))
        results[name] = {"fit_drift": drift, "guard_tv": gtv,
                         "selectivity": (drift / gtv) if gtv > 1e-9 else None}
        print(f"{name}: fit {drift:+.4f}, guard {gtv:.5f}, selectivity {results[name]['selectivity']}", flush=True)

    layer.weight.data = W  # restore
    # verify restoration exact
    assert torch.equal(layer.weight.data, W)

    out = {"checkpoint": "roneneldan/TinyStories-1M", "scale": scale,
           "directions": results,
           "hypothesis": "guard-orthogonalized direction should dominate on selectivity — "
                         "veto geometry discriminates direction quality, not just scale"}
    with open(WORK / "panopticon-20261125" / "rsi-direction-selectivity.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps({k: round(v["selectivity"], 3) if v["selectivity"] else None for k, v in results.items()}))


if __name__ == "__main__":
    main()
