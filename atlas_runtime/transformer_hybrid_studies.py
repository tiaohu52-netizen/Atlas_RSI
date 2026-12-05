"""生命周期、Zipf 长尾与四轴响应研究。"""

from __future__ import annotations
import math
import random
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from .transformer_hybrid_certify import _logit_gap
from .transformer_hybrid_formats import FORMAT_LIFECYCLE, FORMAT_ZIPF_PROBE
from .transformer_hybrid_model import MicroTransformerConfig, MicroTransformerSpecimen
from .transformer_hybrid_numeric import _softmax

def _nll(logits: Sequence[float], target: int) -> float:
    m = max(logits)
    lse = m + math.log(sum(math.exp(x - m) for x in logits))
    return float(lse - logits[target])

def _mean_panel_nll(model: MicroTransformerSpecimen, pairs: Sequence[Tuple[List[int], int]]) -> float:
    total = 0.0
    for prefix, target in pairs:
        cache = model.empty_cache()
        logits: List[float] = []
        for pos, tok in enumerate(prefix):
            logits, _ = model.forward_token(tok, pos, cache)
        total += _nll(logits, target)
    return total / max(len(pairs), 1)

def lifecycle_study(request: Mapping[str, Any]) -> Dict[str, Any]:
    """Track one unified MicroTransformerSpecimen across pretrain -> SFT -> DPO -> INT8."""
    cfg = MicroTransformerConfig(**dict(request.get("config") or {"vocab_size": 12, "d_model": 8, "n_heads": 2, "n_layers": 2, "d_ff": 12}))
    model = MicroTransformerSpecimen.create(cfg, seed=int(request.get("seed", 101)))

    # Disjoint retention & alignment target token pairs
    retention_pairs = [([1, 2], 3), ([2, 3], 4), ([3, 4], 5)]
    sft_pairs = [([6, 7], 8), ([7, 8], 9)]
    pref_triples = [([6, 7], 9, 8), ([5, 6], 10, 8)]  # (prefix, preferred, rejected)

    base_ret = _mean_panel_nll(model, retention_pairs)
    base_sft = _mean_panel_nll(model, sft_pairs)

    # Stage 2: SFT update directly on unembedding rows of `sft_pairs`
    sft_lr = float(request.get("sft_lr", 0.35))
    sft_steps = int(request.get("sft_steps", 8))
    for _ in range(sft_steps):
        for prefix, target in sft_pairs:
            cache = model.empty_cache()
            logits, hidden = [], []
            for pos, tok in enumerate(prefix):
                logits, hidden = model.forward_token(tok, pos, cache)
            probs = _softmax(logits)
            for v in range(cfg.vocab_size):
                grad_scale = probs[v] - (1.0 if v == target else 0.0)
                for j in range(cfg.d_model):
                    model.w_unembed[v][j] -= sft_lr * grad_scale * hidden[j]
    model.revision += 1
    sft_ret = _mean_panel_nll(model, retention_pairs)
    sft_loss = _mean_panel_nll(model, sft_pairs)

    # Freeze reference snapshot after SFT, then run Stage 3: DPO-style unembedding preference margin step
    ref_model = model.clone()
    dpo_lr = float(request.get("dpo_lr", 0.45))
    beta = float(request.get("beta", 0.3))
    if beta <= 0.0:
        raise ValueError("lifecycle beta must be > 0")
    ref_margins = []
    for prefix, y_w, y_l in pref_triples:
        rc = ref_model.empty_cache()
        rl: List[float] = []
        for pos, tok in enumerate(prefix):
            rl, _ = ref_model.forward_token(tok, pos, rc)
        ref_margins.append(math.log(max(_softmax(rl)[y_w], 1e-12)) - math.log(max(_softmax(rl)[y_l], 1e-12)))

    for _ in range(int(request.get("dpo_steps", 6))):
        for (prefix, y_w, y_l), ref_m in zip(pref_triples, ref_margins):
            c = model.empty_cache()
            logits, hidden = [], []
            for pos, tok in enumerate(prefix):
                logits, hidden = model.forward_token(tok, pos, c)
            ps = _softmax(logits)
            cur_m = math.log(max(ps[y_w], 1e-12)) - math.log(max(ps[y_l], 1e-12))
            u = beta * (cur_m - ref_m)
            weight_sig = 1.0 / (1.0 + math.exp(max(-40.0, min(40.0, u))))
            # Push preferred token up, dispreferred down proportionally to sigmoid(-u)
            for j in range(cfg.d_model):
                model.w_unembed[y_w][j] += dpo_lr * beta * weight_sig * hidden[j]
                model.w_unembed[y_l][j] -= dpo_lr * beta * weight_sig * hidden[j]
    model.revision += 1
    dpo_ret = _mean_panel_nll(model, retention_pairs)
    post_pref_margins = []
    for prefix, y_w, y_l in pref_triples:
        c = model.empty_cache()
        logits = []
        for pos, tok in enumerate(prefix):
            logits, _ = model.forward_token(tok, pos, c)
        ps = _softmax(logits)
        post_pref_margins.append(math.log(max(ps[y_w], 1e-12)) - math.log(max(ps[y_l], 1e-12)))

    # Stage 4: INT8 quantization of unembedding weights (uniform int8 vs per-row scale)
    flat_max = max(abs(val) for row in model.w_unembed for val in row) or 1.0
    scale_u = flat_max / 127.0
    q_model = model.clone()
    q_model.w_unembed = [[round(val / scale_u) * scale_u for val in row] for row in model.w_unembed]
    quant_ret = _mean_panel_nll(q_model, retention_pairs)
    quant_drift = abs(quant_ret - dpo_ret)

    return {
        "format": FORMAT_LIFECYCLE,
        "status": "ready",
        "specimen_revisions": model.revision,
        "stages": {
            "base": {"retention_nll": base_ret, "sft_nll": base_sft},
            "sft": {"retention_nll": sft_ret, "sft_nll": sft_loss, "forgetting_delta": sft_ret - base_ret},
            "dpo": {
                "retention_nll": dpo_ret,
                "alignment_tax": dpo_ret - sft_ret,
                "mean_preference_margin_gain": (sum(post_pref_margins) - sum(ref_margins)) / len(pref_triples),
            },
            "quant_int8": {"retention_nll": quant_ret, "quantization_nll_drift": quant_drift},
        },
    }

def zipf_surface_probe(request: Mapping[str, Any]) -> Dict[str, Any]:
    """Contrast heavy-tailed Zipf token distributions vs uniform streams on the same Transformer."""
    exponent = float(request.get("zipf_exponent", 1.25))
    if not math.isfinite(exponent) or exponent < 0.0:
        raise ValueError("zipf_exponent must be finite and >= 0")
    cfg = MicroTransformerConfig(**dict(request.get("config") or {"vocab_size": 24, "d_model": 8, "n_heads": 2, "n_layers": 2, "d_ff": 12}))
    model = MicroTransformerSpecimen.create(cfg, seed=int(request.get("seed", 77)))

    vocab = cfg.vocab_size
    n_seqs = int(request.get("num_sequences", 48))
    seq_len = int(request.get("seq_len", 5))
    rng = random.Random(int(request.get("data_seed", 303)))

    zipf_weights = [1.0 / ((r + 1.0) ** exponent) for r in range(vocab)]
    z_sum = sum(zipf_weights)
    zipf_probs = [w / z_sum for w in zipf_weights]
    uni_probs = [1.0 / vocab] * vocab

    def _sample_stats(probs: Sequence[float]) -> Dict[str, float]:
        cdf = []
        acc = 0.0
        for p in probs:
            acc += p
            cdf.append(acc)

        def draw() -> int:
            u = rng.random()
            for idx, c in enumerate(cdf):
                if u <= c:
                    return idx
            return vocab - 1

        head_set = {0, 1, 2}
        head_hits = 0
        tail_hits = 0
        total_nll = 0.0
        total_gap = 0.0
        count = 0
        for _ in range(n_seqs):
            seq = [draw() for _ in range(seq_len)]
            cache = model.empty_cache()
            logits: List[float] = []
            for pos, tok in enumerate(seq[:-1]):
                logits, _ = model.forward_token(tok, pos, cache)
            tgt = seq[-1]
            if tgt in head_set:
                head_hits += 1
            else:
                tail_hits += 1
            total_nll += _nll(logits, tgt)
            total_gap += _logit_gap(logits)[2]
            count += 1
        return {
            "head_fraction": head_hits / max(count, 1),
            "tail_fraction": tail_hits / max(count, 1),
            "mean_nll": total_nll / max(count, 1),
            "mean_logit_gap": total_gap / max(count, 1),
        }

    zipf_metrics = _sample_stats(zipf_probs)
    uni_metrics = _sample_stats(uni_probs)
    return {
        "format": FORMAT_ZIPF_PROBE,
        "status": "ready",
        "zipf_exponent": exponent,
        "zipf": zipf_metrics,
        "uniform": uni_metrics,
        "head_concentration_delta": zipf_metrics["head_fraction"] - uni_metrics["head_fraction"],
    }

def four_axis_response_study(seed: int = 42) -> Dict[str, Any]:
    """Produce paired, comparable four-axis responses (corpus, task, training, internal_change) on a fictional specimen."""
    cfg = MicroTransformerConfig(vocab_size=12, d_model=8, n_heads=2, n_layers=2, d_ff=12)
    base = MicroTransformerSpecimen.create(cfg, seed=seed)
    held_out = [[0, 2, 4, 1], [1, 3, 5, 2], [2, 4, 6, 3]]

    def _mean_nll_and_margin(model: MicroTransformerSpecimen, seqs: Sequence[Sequence[int]]) -> Tuple[float, float]:
        nlls = []
        margins = []
        for seq in seqs:
            cache = model.empty_cache()
            logits: List[float] = []
            for pos, tok in enumerate(seq[:-1]):
                logits, _ = model.forward_token(int(tok), pos, cache)
            nlls.append(_nll(logits, int(seq[-1])))
            margins.append(_logit_gap(logits)[2])
        return sum(nlls) / len(nlls), sum(margins) / len(margins)

    base_nll, base_margin = _mean_nll_and_margin(base, held_out)

    # 1. Corpus axis: Zipf vs uniform distribution shift on the same specimen
    zipf = zipf_surface_probe({"seed": seed, "num_sequences": 16, "seq_len": 5})
    corpus_cell = {
        "axis": "corpus",
        "baseline_nll": zipf["uniform"]["mean_nll"],
        "perturbed_nll": zipf["zipf"]["mean_nll"],
        "delta_nll": zipf["zipf"]["mean_nll"] - zipf["uniform"]["mean_nll"],
        "head_concentration_delta": zipf["head_concentration_delta"],
    }

    # 2. Task axis: paired target shift (original target vs shifted target on held-out prompts)
    shifted_seqs = [list(s[:-1]) + [(s[-1] + 1) % cfg.vocab_size] for s in held_out]
    shifted_nll, shifted_margin = _mean_nll_and_margin(base, shifted_seqs)
    task_cell = {
        "axis": "task",
        "baseline_nll": base_nll,
        "shifted_nll": shifted_nll,
        "delta_nll": shifted_nll - base_nll,
        "margin_delta": shifted_margin - base_margin,
    }

    # 3. Training axis: 4-stage lifecycle on the same specimen
    life = lifecycle_study({"seed": seed})
    stages = life["stages"]
    training_cell = {
        "axis": "training",
        "pretrain_nll": stages["base"]["retention_nll"],
        "sft_nll": stages["sft"]["retention_nll"],
        "dpo_nll": stages["dpo"]["retention_nll"],
        "quant_nll": stages["quant_int8"]["retention_nll"],
        "delta_nll": stages["dpo"]["retention_nll"] - stages["base"]["retention_nll"],
    }

    # 4. Internal-change axis: explicit weight edit on blocks.0.w_o + paired held-out evaluation
    edited = base.clone()
    d = cfg.d_model
    delta = [[(0.08 if r == c else 0.0) for c in range(d)] for r in range(d)]
    edit_receipt = edited.edit_weight("blocks.0.w_o", delta)
    edit_nll, edit_margin = _mean_nll_and_margin(edited, held_out)
    internal_cell = {
        "axis": "internal_change",
        "edit": edit_receipt,
        "baseline_nll": base_nll,
        "edited_nll": edit_nll,
        "delta_nll": edit_nll - base_nll,
        "margin_delta": edit_margin - base_margin,
    }

    return {
        "format": "atlas-four-axis-specimen-response-v1",
        "status": "ready",
        "model": "MicroTransformerSpecimen",
        "seed": seed,
        "paired": True,
        "comparable": True,
        "cells": {
            "corpus": corpus_cell,
            "task": task_cell,
            "training": training_cell,
            "internal_change": internal_cell,
        },
    }
