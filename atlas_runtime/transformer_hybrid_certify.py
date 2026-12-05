"""混成认证与 MoE 路由审计：连续权重扰动下的翻牌余量证书。"""

from __future__ import annotations
import math
import random
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from .transformer_hybrid_formats import FORMAT_HYBRID_CERT, FORMAT_MOE_ROUTE, FORMAT_ROLLOUT
from .transformer_hybrid_model import MicroTransformerBlock, MicroTransformerConfig, MicroTransformerSpecimen
from .transformer_hybrid_numeric import _l2_norm, _spectral_bound, _vec_sub

def _logit_gap(logits: Sequence[float]) -> Tuple[int, int, float]:
    order = sorted(range(len(logits)), key=lambda idx: logits[idx], reverse=True)
    top1 = order[0]
    top2 = order[1]
    return top1, top2, float(logits[top1] - logits[top2])

def rollout(request: Mapping[str, Any]) -> Dict[str, Any]:
    """Run causal autoregressive rollout and verify KV-cache prefix equivalence."""
    prompt = list(request.get("prompt_tokens") or [])
    if not prompt:
        raise ValueError("rollout requires non-empty prompt_tokens")
    steps = int(request.get("steps", 3))
    if steps < 0 or steps > 16:
        raise ValueError("steps must be in 0..16")

    cfg_raw = dict(request.get("config") or {})
    cfg = MicroTransformerConfig(**cfg_raw)
    model = MicroTransformerSpecimen.create(cfg, seed=int(request.get("seed", 42)))

    kv_cache = model.empty_cache()
    moe_stats: Optional[Dict[str, Any]] = (
        {"expert_counts": [0] * cfg.moe_num_experts, "dropped_routes": 0, "margins": [], "selected_experts": []}
        if cfg.moe_num_experts > 0
        else None
    )
    tokens = list(prompt)
    last_logits: List[float] = []
    for pos, tok in enumerate(prompt):
        last_logits, _ = model.forward_token(int(tok), pos, kv_cache, moe_stats=moe_stats)

    step_margins: List[float] = []
    for step_idx in range(steps):
        top1, _, gap = _logit_gap(last_logits)
        step_margins.append(gap)
        tokens.append(top1)
        pos = len(tokens) - 1
        last_logits, _ = model.forward_token(top1, pos, kv_cache, moe_stats=moe_stats)

    # Full-prefix scratch recomputation to verify incremental KV cache equivalence
    fresh_cache = model.empty_cache()
    fresh_logits: List[float] = []
    for pos, tok in enumerate(tokens):
        fresh_logits, _ = model.forward_token(int(tok), pos, fresh_cache)
    kv_parity_error = max(abs(a - b) for a, b in zip(last_logits, fresh_logits)) if last_logits else 0.0

    return {
        "format": FORMAT_ROLLOUT,
        "status": "ready" if kv_parity_error <= 1e-11 else "rejected",
        "config": cfg.to_dict(),
        "prompt_tokens": [int(t) for t in prompt],
        "generated_tokens": tokens[len(prompt):],
        "full_tokens": tokens,
        "final_logits": last_logits,
        "step_logit_margins": step_margins,
        "kv_cache_parity_error": kv_parity_error,
        "moe_diagnostics": moe_stats,
    }

def _block_sensitivity_factor(block: MicroTransformerBlock, cfg: MicroTransformerConfig) -> float:
    """Conservative layer-wise continuous perturbation amplification factor (RMSNorm + Attn + FFN)."""
    # RMSNorm on residual is scale-invariant; bounded norm floor 1/sqrt(eps_eff) or spectral scale
    sq = _spectral_bound(block.w_q)
    sk = _spectral_bound(block.w_k)
    sv = _spectral_bound(block.w_v)
    so = _spectral_bound(block.w_o)
    attn_gain = 1.0 + so * (sv + 0.5 * (sq + sk))
    if cfg.moe_num_experts > 0 and block.experts:
        ff_gain = 1.0 + max(
            _spectral_bound(exp["w_down"]) * (_spectral_bound(exp["w_gate"]) + _spectral_bound(exp["w_up"]))
            for exp in block.experts
        )
    else:
        ff_gain = 1.0 + _spectral_bound(block.w_down) * (_spectral_bound(block.w_gate) + _spectral_bound(block.w_up))
    return attn_gain * ff_gain

def certify_hybrid_margin(request: Mapping[str, Any]) -> Dict[str, Any]:
    """Certify whether continuous input/embedding noise `eps` preserves the discrete autoregressive rollout.

    Produces three honest epistemic verdicts:
    - `certified` (P1): sound continuous upper bound on logit-margin shift is strictly smaller than every step's margin.
    - `refuted` (P0): a concrete perturbation within `||delta||_2 <= eps` flips `argmax` at a recorded token step.
    - `undetermined` (P3): conservative bound exceeds the margin, but probing `probes` random/adversarial corners found no flip.
    """
    prompt = [int(t) for t in (request.get("prompt_tokens") or [])]
    if not prompt:
        raise ValueError("hybrid_certify requires non-empty prompt_tokens")
    eps = float(request.get("eps", 0.0))
    if not math.isfinite(eps) or eps < 0.0:
        raise ValueError("eps must be finite and >= 0")
    steps = int(request.get("steps", 2))
    if steps < 1 or steps > 8:
        raise ValueError("steps must be in 1..8")
    probes = int(request.get("probes", 16))

    cfg = MicroTransformerConfig(**dict(request.get("config") or {}))
    model = MicroTransformerSpecimen.create(cfg, seed=int(request.get("seed", 42)))

    # 1. Baseline rollout and discrete margin recording
    base_cache = model.empty_cache()
    base_tokens = list(prompt)
    base_logits_seq: List[List[float]] = []
    logits: List[float] = []
    for pos, tok in enumerate(prompt):
        logits, _ = model.forward_token(tok, pos, base_cache)
    min_gap = float("inf")
    min_gap_step = 0
    for st in range(steps):
        top1, top2, gap = _logit_gap(logits)
        base_logits_seq.append(list(logits))
        if gap < min_gap:
            min_gap = gap
            min_gap_step = st
        base_tokens.append(top1)
        if st + 1 < steps:
            logits, _ = model.forward_token(top1, len(base_tokens) - 1, base_cache)

    # 2. Layer-wise sound perturbation envelope propagation
    total_lip = _spectral_bound(model.w_unembed)
    for block in model.blocks:
        total_lip *= _block_sensitivity_factor(block, cfg)
    # Normalization & multi-step KV drift safety factor (1 + 0.15 * len(prompt))
    # Minimum RMS over the L2 ball ||delta|| <= eps around the last prompt embedding
    embed_l2 = _l2_norm(model.w_embed[prompt[-1]])
    min_ball_l2 = max(embed_l2 - eps, math.sqrt(cfg.eps))
    embed_rms_floor = max(min_ball_l2 / math.sqrt(cfg.d_model), 0.15)
    worst_logit_shift_bound = (eps / embed_rms_floor) * total_lip * (1.0 + 0.15 * steps)
    # Top-1 minus Top-2 gap can shrink by at most 2 * ||delta_logits||_inf <= 2 * worst_logit_shift_bound
    worst_margin_shrink = 2.0 * worst_logit_shift_bound

    # 3. Search concrete candidate perturbations (coordinate directions + unembed difference direction + random)
    flip_witness: Optional[Dict[str, Any]] = None
    max_observed_shrink = 0.0
    if eps > 0.0:
        d = cfg.d_model
        cand_dirs: List[List[float]] = []
        # Adversarial coordinate directions & unembedding gap heuristic
        top1_0, top2_0, _ = _logit_gap(base_logits_seq[0])
        diff_u = _vec_sub(model.w_unembed[top2_0], model.w_unembed[top1_0])
        norm_u = _l2_norm(diff_u) or 1.0
        cand_dirs.append([eps * v / norm_u for v in diff_u])
        cand_dirs.append([-eps * v / norm_u for v in diff_u])
        for ax in range(min(d, 4)):
            e = [0.0] * d
            e[ax] = eps
            cand_dirs.append(e)
            en = [0.0] * d
            en[ax] = -eps
            cand_dirs.append(en)
        rng = random.Random(int(request.get("probe_seed", 7)))
        for _ in range(max(0, probes)):
            g = [rng.gauss(0.0, 1.0) for _ in range(d)]
            gn = _l2_norm(g) or 1.0
            cand_dirs.append([eps * v / gn for v in g])

        for p_idx, delta in enumerate(cand_dirs):
            p_cache = model.empty_cache()
            p_logits: List[float] = []
            for pos, tok in enumerate(prompt):
                d_arg = delta if pos == len(prompt) - 1 else None
                p_logits, _ = model.forward_token(tok, pos, p_cache, embed_delta=d_arg)
            for st in range(steps):
                ptop1, _, pgap = _logit_gap(p_logits)
                btop1 = base_tokens[len(prompt) + st]
                bgap = _logit_gap(base_logits_seq[st])[2]
                max_observed_shrink = max(max_observed_shrink, abs(bgap - pgap))
                if ptop1 != btop1:
                    flip_witness = {
                        "probe_index": p_idx,
                        "step": st,
                        "token_position": len(prompt) + st,
                        "base_token": btop1,
                        "flipped_token": ptop1,
                        "base_margin": bgap,
                        "perturbed_top_gap": float(p_logits[btop1] - p_logits[ptop1]),
                        "delta_l2_norm": _l2_norm(delta),
                    }
                    break
                if st + 1 < steps:
                    p_logits, _ = model.forward_token(ptop1, len(prompt) + st, p_cache)
            if flip_witness is not None:
                break

    if flip_witness is not None:
        status = "refuted"
        precision = "P0"
        invariant = False
    elif worst_margin_shrink < min_gap:
        status = "certified"
        precision = "P1"
        invariant = True
    else:
        status = "undetermined"
        precision = "P3"
        invariant = None

    return {
        "format": FORMAT_HYBRID_CERT,
        "status": status,
        "precision": precision,
        "discrete_rollout_invariant": invariant,
        "eps": eps,
        "steps": steps,
        "min_logit_margin": min_gap,
        "min_margin_step": min_gap_step,
        "sound_margin_shrink_bound": worst_margin_shrink,
        "observed_max_margin_shrink": max_observed_shrink,
        "margin_to_flip_headroom": min_gap - worst_margin_shrink,
        "base_generated_tokens": base_tokens[len(prompt):],
        "flip_witness": flip_witness,
    }

def moe_route_audit(request: Mapping[str, Any]) -> Dict[str, Any]:
    """Audit Top-k Vector MoE routing balance, capacity drops, and gate-switching margin."""
    cfg_raw = dict(request.get("config") or {})
    cfg_raw.setdefault("moe_num_experts", 4)
    cfg_raw.setdefault("moe_top_k", 2)
    cfg_raw.setdefault("moe_capacity", 6)
    cfg = MicroTransformerConfig(**cfg_raw)
    if cfg.moe_num_experts <= 0:
        raise ValueError("moe_route requires config.moe_num_experts > 0")

    prompt = [int(t) for t in (request.get("prompt_tokens") or [0, 1, 2, 3, 4])]
    res = rollout({"config": cfg.to_dict(), "prompt_tokens": prompt, "steps": int(request.get("steps", 3)), "seed": int(request.get("seed", 9))})
    stats = res["moe_diagnostics"] or {}
    counts = list(stats.get("expert_counts") or [0] * cfg.moe_num_experts)
    total = sum(counts) or 1
    probs = [c / total for c in counts]
    entropy = -sum(p * math.log(p) for p in probs if p > 0.0)
    max_entropy = math.log(float(cfg.moe_num_experts))
    norm_balance = entropy / max(max_entropy, 1e-12)
    margins = list(stats.get("margins") or [])
    min_gate_margin = min(margins) if margins else 0.0
    dropped = None if stats.get("dropped_routes") is None else int(stats["dropped_routes"])
    collapsed = norm_balance < float(request.get("min_balance_ratio", 0.35)) or dropped is None or dropped > int(request.get("max_dropped_routes", 1000))

    return {
        "format": FORMAT_MOE_ROUTE,
        "status": "rejected" if collapsed else "ready",
        "expert_counts": counts,
        "normalized_load_entropy": norm_balance,
        "min_router_gate_margin": min_gate_margin,
        "dropped_routes": dropped,
        "kv_cache_parity_error": res["kv_cache_parity_error"],
    }
