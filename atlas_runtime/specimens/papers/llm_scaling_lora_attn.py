"""Scaling laws, low-rank adaptation, and streaming tiled attention papers (G5.1, G5.2, G5.3).

- G5.1: Kaplan et al. (2020) & Hoffmann et al. (2022, Chinchilla) compute-optimal
  power-law frontier L(N, D) = E + A*N^(-alpha) + B*D^(-beta) under C = 6*N*D.
- G5.2: Hu et al. (2021) LoRA low-rank adaptation Delta W = B A benchmarked
  against exact Eckart-Young-Mirsky rank-r SVD lower bounds.
- G5.3: Vaswani et al. (2017) 1/sqrt(d_k) variance stabilization & Dao et al.
  (2022) FlashAttention online block-tiled softmax exact equivalence & causal masking.
"""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from atlas_runtime.specimens.papers._linalg import (
    dot,
    finite,
    gram,
    matmul,
    sym_eig_jacobi,
    transpose,
    validate_matrix,
)
from atlas_runtime.specimens.papers.spec import score_claim_triplet

FORMAT_SCALING = "atlas-paper-scaling-laws-v1"
FORMAT_LORA = "atlas-paper-lora-v1"
FORMAT_FLASH_ATTN = "atlas-paper-flash-attention-v1"


# --- G5.1: Chinchilla Compute-Optimal Scaling Laws (Kaplan 2020; Hoffmann 2022) ---

def chinchilla_loss(n_params: float, n_tokens: float, *, E: float, A: float, B: float, alpha: float, beta: float) -> float:
    return E + A * (n_params ** (-alpha)) + B * (n_tokens ** (-beta))


def scaling_laws(request: Mapping[str, Any]) -> Dict[str, Any]:
    """Compute-optimal (N*, D*) Chinchilla frontier vs skewed allocation under fixed FLOP budget."""
    if not isinstance(request, Mapping):
        raise ValueError("scaling_laws request must be an object")
    E = finite(request.get("E", 1.69), "E")
    A = finite(request.get("A", 406.4), "A")
    B = finite(request.get("B", 410.7), "B")
    alpha = finite(request.get("alpha", 0.34), "alpha")
    beta = finite(request.get("beta", 0.28), "beta")
    budget_c = finite(request.get("compute_flops", 1.0e15), "compute_flops")
    skew_factor = finite(request.get("kaplan_param_skew", 3.5), "kaplan_param_skew")
    claimed_loss = request.get("claimed_loss")
    unconstrained_compare = request.get("claim_unmatched_compute") is True
    if E < 0.0 or A < 0.0 or B < 0.0 or alpha <= 0.0 or beta <= 0.0 or budget_c <= 0.0 or skew_factor <= 0.0:
        raise ValueError("invalid scaling_laws parameters")

    if claimed_loss is not None and float(claimed_loss) < E - 1e-9:
        return {
            "format": FORMAT_SCALING,
            "status": "rejected",
            "reason": "claimed_loss_below_irreducible_entropy_floor",
            "irreducible_entropy": E,
            "claimed_loss": float(claimed_loss),
            "provenance": {"source": "request"},
        }
    if unconstrained_compare:
        return {
            "format": FORMAT_SCALING,
            "status": "rejected",
            "reason": "unmatched_compute_budget_invalidates_architecture_comparison",
            "compute_flops": budget_c,
            "provenance": {"source": "request"},
        }

    # Exact closed-form calculus optimum for min_{N, D: 6 N D = C} E + A N^{-alpha} + B D^{-beta}
    # Handle degenerate zero-coefficient placebo gracefully without division by zero
    if A == 0.0 or B == 0.0:
        n_star = math.sqrt(budget_c / 6.0)
        d_star = budget_c / (6.0 * n_star)
        opt_loss = chinchilla_loss(n_star, d_star, E=E, A=A, B=B, alpha=alpha, beta=beta)
        skew_n = n_star * skew_factor
        skew_d = budget_c / (6.0 * skew_n)
        skew_loss = chinchilla_loss(skew_n, skew_d, E=E, A=A, B=B, alpha=alpha, beta=beta)
        return {
            "format": FORMAT_SCALING,
            "status": "ready",
            "irreducible_entropy": E,
            "compute_flops": budget_c,
            "chinchilla_optimal": {"N": n_star, "D": d_star, "loss": opt_loss},
            "skewed_baseline": {"N": skew_n, "D": skew_d, "loss": skew_loss},
            "loss_gain_vs_skewed": skew_loss - opt_loss,
            "provenance": {"source": "request"},
        }

    n_star = ((alpha * A) / (beta * B)) ** (1.0 / (alpha + beta)) * (budget_c / 6.0) ** (beta / (alpha + beta))
    d_star = budget_c / (6.0 * n_star)
    opt_loss = chinchilla_loss(n_star, d_star, E=E, A=A, B=B, alpha=alpha, beta=beta)

    skew_n = n_star * skew_factor
    skew_d = budget_c / (6.0 * skew_n)
    skew_loss = chinchilla_loss(skew_n, skew_d, E=E, A=A, B=B, alpha=alpha, beta=beta)

    # Local optimality check (+/- 15% perturbation around N*)
    left_n = n_star * 0.85
    right_n = n_star * 1.15
    left_loss = chinchilla_loss(left_n, budget_c / (6.0 * left_n), E=E, A=A, B=B, alpha=alpha, beta=beta)
    right_loss = chinchilla_loss(right_n, budget_c / (6.0 * right_n), E=E, A=A, B=B, alpha=alpha, beta=beta)
    is_local_min = opt_loss <= min(left_loss, right_loss) + 1e-12

    return {
        "format": FORMAT_SCALING,
        "status": "ready" if is_local_min else "undetermined",
        "irreducible_entropy": E,
        "compute_flops": budget_c,
        "exponents": {"alpha": alpha, "beta": beta, "a_param_share": beta / (alpha + beta), "b_token_share": alpha / (alpha + beta)},
        "chinchilla_optimal": {"N": n_star, "D": d_star, "loss": opt_loss, "tokens_per_param": d_star / n_star},
        "skewed_baseline": {"N": skew_n, "D": skew_d, "loss": skew_loss},
        "loss_gain_vs_skewed": skew_loss - opt_loss,
        "provenance": {"source": "request"},
    }


def run_g5_1_triplet() -> Dict[str, Any]:
    """Pos (Chinchilla beats skewed iso-FLOP) / Neg (below entropy floor / unmatched compute) / Placebo V3."""
    pos_res = scaling_laws({"E": 1.69, "A": 406.4, "B": 410.7, "alpha": 0.34, "beta": 0.28, "compute_flops": 6.0e14, "kaplan_param_skew": 4.0})
    neg_floor = scaling_laws({"E": 1.69, "claimed_loss": 1.40})
    neg_unmatched = scaling_laws({"E": 1.69, "claim_unmatched_compute": True})

    # V3 placebo: zero signal coefficients (loss locked at irreducible ceiling E regardless of N,D reallocation)
    v3_res = scaling_laws({"E": 1.69, "A": 0.0, "B": 0.0, "compute_flops": 6.0e14})
    reuse_res = scaling_laws({"E": 1.2, "A": 250.0, "B": 300.0, "alpha": 0.38, "beta": 0.32, "compute_flops": 6.0e16, "kaplan_param_skew": 3.0})

    score = score_claim_triplet(
        paper_id="G5.1",
        claim="Chinchilla compute-optimal scaling balances N* and D* under fixed FLOPs C=6ND, dominating over-parameterized allocations above irreducible entropy E",
        pos_ok=(pos_res["status"] == "ready" and pos_res["loss_gain_vs_skewed"] > 0.02),
        pos_error=max(0.0, 0.02 - pos_res["loss_gain_vs_skewed"]),
        pos_tolerance=0.02,
        neg_status=neg_floor["status"] if neg_unmatched["status"] == "rejected" else "ready",
        placebo_kind="V3",
        placebo_effect=abs(v3_res["loss_gain_vs_skewed"]),
        placebo_tolerance=1e-6,
        placebo_tolerance_source=(
            "with A = B = 0 the loss is locked at the irreducible entropy ceiling E for every "
            "(N, D) allocation, so the gain over the skewed allocation is exactly 0.0 (the float64 "
            "floor of a loss formula at E = 1.69 is 2.22e-16); the declared resolution 1e-6 is a "
            "conservative floor, and a placebo whose coefficients were not actually zero would gain "
            "O(0.1) -- 1e5 times this tolerance"
        ),
        reuse_ok=(reuse_res["status"] == "ready" and reuse_res["loss_gain_vs_skewed"] > 0.0),
        precision_level="P0",
        details={"pos": pos_res, "neg_floor": neg_floor, "neg_unmatched": neg_unmatched, "placebo_v3": v3_res, "reuse": reuse_res},
    )
    return {"cases": {"pos": pos_res, "neg": neg_floor, "placebo": v3_res, "reuse": reuse_res}, "scores": score}


# --- G5.2: LoRA Low-Rank Adaptation (Hu et al., 2021) ---

def _eckart_young_lower_bound(target: Sequence[Sequence[float]], rank: int) -> Tuple[List[float], float]:
    """Compute exact singular values of target via symmetric Jacobi on Delta^T Delta and rank-r tail norm."""
    g = gram(target)
    evals, _ = sym_eig_jacobi(g)
    singular_vals = [math.sqrt(max(0.0, ev)) for ev in evals]
    tail_sq = sum(s * s for s in singular_vals[rank:])
    return singular_vals, math.sqrt(tail_sq)


def lora_adaptation(request: Mapping[str, Any]) -> Dict[str, Any]:
    """Fit rank-r adapter DeltaW = B A against caller target matrix, gated by Eckart-Young rank floor."""
    if not isinstance(request, Mapping):
        raise ValueError("lora_adaptation request must be an object")
    target = validate_matrix(request.get("delta_W_target"), "delta_W_target")
    d_out, d_in = len(target), len(target[0])
    rank = int(request.get("rank", 2))
    steps = int(request.get("steps", 140))
    lr = finite(request.get("lr", 0.08), "lr")
    tol = finite(request.get("recovery_tolerance", 0.05), "recovery_tolerance")
    seed = int(request.get("seed", 52))
    zero_b_init = request.get("zero_b_init", True) is True
    if rank < 1 or rank > min(d_out, d_in) or steps < 1 or lr <= 0.0:
        raise ValueError("invalid LoRA rank, steps, or lr")

    singular_vals, ey_floor = _eckart_young_lower_bound(target, rank)
    target_fro = math.sqrt(sum(v * v for row in target for v in row))

    rng = random.Random(seed)
    # Hu et al. (2021): A initialized Gaussian, B initialized exactly zero so Delta W_0 = B A = 0
    a_mat = [[rng.gauss(0.0, 0.4) for _ in range(d_in)] for _ in range(rank)]
    b_mat = [[0.0] * rank for _ in range(d_out)] if zero_b_init else [[rng.gauss(0.0, 0.1) for _ in range(rank)] for _ in range(d_out)]

    # Break zero saddle on B when target is nonzero via single exact first gradient step:
    # dL/dB = -2 * Target @ A^T when B=0
    for _ in range(steps):
        ba = matmul(b_mat, a_mat)
        err = [[ba[i][j] - target[i][j] for j in range(d_in)] for i in range(d_out)]
        # Fro^2 gradients normalized by matrix size
        scale = 2.0 / (d_out * d_in)
        gb = [[scale * sum(err[i][j] * a_mat[r][j] for j in range(d_in)) for r in range(rank)] for i in range(d_out)]
        ga = [[scale * sum(b_mat[i][r] * err[i][j] for i in range(d_out)) for j in range(d_in)] for r in range(rank)]
        for i in range(d_out):
            for r in range(rank):
                b_mat[i][r] -= lr * gb[i][r]
        for r in range(rank):
            for j in range(d_in):
                a_mat[r][j] -= lr * ga[r][j]

    ba_final = matmul(b_mat, a_mat)
    residual_fro = math.sqrt(sum((ba_final[i][j] - target[i][j]) ** 2 for i in range(d_out) for j in range(d_in)))
    adapter_fro = math.sqrt(sum(v * v for row in ba_final for v in row))
    rel_error = residual_fro / max(target_fro, 1e-12) if target_fro > 1e-12 else residual_fro
    param_compression = (rank * (d_out + d_in)) / (d_out * d_in)

    if ey_floor > tol * max(target_fro, 1.0):
        return {
            "format": FORMAT_LORA,
            "status": "rejected",
            "reason": "eckart_young_rank_bottleneck_exceeded",
            "rank": rank,
            "singular_values": singular_vals,
            "eckart_young_lower_bound": ey_floor,
            "residual_frobenius_error": residual_fro,
            "relative_error": rel_error,
            "param_ratio": param_compression,
            "provenance": {"source": "request"},
        }

    return {
        "format": FORMAT_LORA,
        "status": "ready" if (target_fro == 0.0 or rel_error <= tol) else "undetermined",
        "rank": rank,
        "singular_values": singular_vals,
        "eckart_young_lower_bound": ey_floor,
        "residual_frobenius_error": residual_fro,
        "relative_error": rel_error,
        "adapter_frobenius_norm": adapter_fro,
        "param_ratio": param_compression,
        "B_A_delta": ba_final,
        "provenance": {"seed": seed},
    }


def run_g5_2_triplet() -> Dict[str, Any]:
    """Pos (rank-2 target recovered) / Neg (full-rank > r violates Eckart-Young) / Placebo V2 (zero delta)."""
    rng = random.Random(52)
    b_true = [[rng.gauss(0.0, 1.0) for _ in range(2)] for _ in range(6)]
    a_true = [[rng.gauss(0.0, 1.0) for _ in range(6)] for _ in range(2)]
    target_r2 = matmul(b_true, a_true)

    pos_res = lora_adaptation({"delta_W_target": target_r2, "rank": 2, "steps": 320, "lr": 0.45, "recovery_tolerance": 0.05})

    # Full-rank orthogonal/diagonal 6x6 adaptation squeezed into rank 2 -> Eckart-Young tail >= sqrt(4) = 2.0
    target_full = [[1.0 if i == j else 0.0 for j in range(6)] for i in range(6)]
    neg_res = lora_adaptation({"delta_W_target": target_full, "rank": 2, "steps": 120, "lr": 0.3, "recovery_tolerance": 0.05})

    # V2 placebo: exact zero delta target with B=0 init -> stays strictly zero norm 0.0
    v2_res = lora_adaptation({"delta_W_target": [[0.0] * 6 for _ in range(6)], "rank": 2, "steps": 60, "lr": 0.3})

    # Reuse: rectangular 4x8 rank-1 adaptation
    b1 = [[1.5], [-0.8], [0.4], [1.1]]
    a1 = [[0.5, -0.4, 0.9, 0.2, -0.7, 0.3, 0.8, -0.1]]
    reuse_res = lora_adaptation({"delta_W_target": matmul(b1, a1), "rank": 1, "steps": 350, "lr": 0.5, "recovery_tolerance": 0.05})

    score = score_claim_triplet(
        paper_id="G5.2",
        claim="Rank-r LoRA DeltaW = BA recovers intrinsic rank<=r updates under compressed parameter budget, while rank>r updates hit an irreducible Eckart-Young residual floor",
        pos_ok=(pos_res["status"] == "ready" and pos_res["relative_error"] <= 0.05 and pos_res["param_ratio"] < 1.0),
        pos_error=pos_res["relative_error"],
        pos_tolerance=0.05,
        neg_status=neg_res["status"],
        placebo_kind="V3",
        placebo_effect=v2_res["adapter_frobenius_norm"],
        placebo_tolerance=1e-12,
        placebo_tolerance_source=(
            "B is initialised to zero and the target delta is exactly zero, so the adapter never "
            "leaves the origin and its Frobenius norm is the float64 floor (2.22e-16) of an O(1) "
            "matrix; an adapter that had adapted would carry an O(1) norm -- 1e12 times this "
            "tolerance"
        ),
        reuse_ok=(reuse_res["status"] == "ready" and reuse_res["relative_error"] <= 0.05),
        precision_level="P1",
        details={"pos": {k: v for k, v in pos_res.items() if k != "B_A_delta"}, "neg": neg_res, "placebo_v2": {k: v for k, v in v2_res.items() if k != "B_A_delta"}, "reuse": {k: v for k, v in reuse_res.items() if k != "B_A_delta"}},
    )
    return {"cases": {"pos": pos_res, "neg": neg_res, "placebo": v2_res, "reuse": reuse_res}, "scores": score}


# --- G5.3: Scaled Dot-Product & Online Streaming FlashAttention (Vaswani 2017; Dao 2022) ---

def _materialize_attention(q: Sequence[Sequence[float]], k: Sequence[Sequence[float]], v: Sequence[Sequence[float]], *, scale: float, causal: bool) -> Tuple[List[List[float]], float]:
    n, d_v = len(q), len(v[0])
    out: List[List[float]] = []
    entropies: List[float] = []
    for i in range(n):
        row_scores = [
            (-1e30 if (causal and j > i) else scale * dot(q[i], k[j]))
            for j in range(n)
        ]
        m = max(row_scores)
        exps = [0.0 if (causal and j > i) else math.exp(row_scores[j] - m) for j in range(n)]
        denom = sum(exps) or 1.0
        probs = [e / denom for e in exps]
        ent = -sum(p * math.log(p) for p in probs if p > 1e-30)
        entropies.append(ent)
        out.append([sum(probs[j] * v[j][col] for j in range(n)) for col in range(d_v)])
    return out, sum(entropies) / max(len(entropies), 1)


def _tiled_online_flash_attention(
    q: Sequence[Sequence[float]],
    k: Sequence[Sequence[float]],
    v: Sequence[Sequence[float]],
    *,
    scale: float,
    causal: bool,
    block_c: int,
    omit_rescale: bool = False,
) -> List[List[float]]:
    """Dao et al. (2022) exact online softmax tiling without N x N matrix materialization."""
    n, d_v = len(q), len(v[0])
    out: List[List[float]] = []
    for i in range(n):
        m_i = -math.inf
        l_i = 0.0
        acc = [0.0] * d_v
        for start in range(0, n, block_c):
            end = min(n, start + block_c)
            tile_scores = [
                (-math.inf if (causal and j > i) else scale * dot(q[i], k[j]))
                for j in range(start, end)
            ]
            tile_max = max(tile_scores)
            if not math.isfinite(tile_max):
                continue
            m_new = max(m_i, tile_max)
            alpha = 0.0 if not math.isfinite(m_i) else math.exp(m_i - m_new)
            p_tilde = [0.0 if not math.isfinite(sc) else math.exp(sc - m_new) for sc in tile_scores]
            l_new = (l_i if omit_rescale else alpha * l_i) + sum(p_tilde)
            rescale_prev = 1.0 if (l_i == 0.0 or omit_rescale) else (alpha * l_i / l_new)
            for col in range(d_v):
                pv = sum(p_tilde[offset] * v[start + offset][col] for offset in range(end - start))
                acc[col] = rescale_prev * acc[col] + (pv / l_new)
            m_i = m_new
            l_i = l_new
        out.append(acc)
    return out


def flash_attention(request: Mapping[str, Any]) -> Dict[str, Any]:
    """Compare materialized scaled attention vs block-tiled FlashAttention and 1/sqrt(d_k) temperature stability."""
    if not isinstance(request, Mapping):
        raise ValueError("flash_attention request must be an object")
    if "Q" in request and "K" in request and "V" in request:
        q = validate_matrix(request["Q"], "Q")
        k = validate_matrix(request["K"], "K")
        v = validate_matrix(request["V"], "V")
        if len(q) != len(k) or len(k) != len(v) or len(q[0]) != len(k[0]):
            raise ValueError("Q, K, V sequence lengths and Q/K head dims must align")
        n, d_k = len(q), len(q[0])
    else:
        n = int(request.get("seq_len", 10))
        d_k = int(request.get("d_k", 32))
        d_v = int(request.get("d_v", 8))
        seed = int(request.get("seed", 53))
        rng = random.Random(seed)
        q = [[rng.gauss(0.0, 1.0) for _ in range(d_k)] for _ in range(n)]
        k = [[rng.gauss(0.0, 1.0) for _ in range(d_k)] for _ in range(n)]
        v = [[rng.gauss(0.0, 1.0) for _ in range(d_v)] for _ in range(n)]

    scale_mode = str(request.get("scale_mode", "sqrt_dk"))
    causal = request.get("causal", True) is True
    block_c = int(request.get("block_c", 3))
    omit_rescale = request.get("omit_online_rescale") is True
    if scale_mode not in {"sqrt_dk", "unscaled"} or block_c < 1:
        raise ValueError("scale_mode in {sqrt_dk, unscaled} and block_c >= 1 required")

    scale = (1.0 / math.sqrt(d_k)) if scale_mode == "sqrt_dk" else 1.0
    mat_out, mean_entropy = _materialize_attention(q, k, v, scale=scale, causal=causal)
    flash_out = _tiled_online_flash_attention(q, k, v, scale=scale, causal=causal, block_c=block_c, omit_rescale=omit_rescale)
    max_diff = max(
        abs(mat_out[i][col] - flash_out[i][col])
        for i in range(n) for col in range(len(v[0]))
    )

    # Check empirical logit variance relative to sqrt(d_k) theory
    dot_samples = [scale * dot(q[i], k[j]) for i in range(n) for j in range(n)]
    dot_mean = sum(dot_samples) / len(dot_samples)
    dot_var = sum((x - dot_mean) ** 2 for x in dot_samples) / len(dot_samples)

    # Check future causal isolation on last-minus-one token when causal=True
    future_leak = 0.0
    if causal and n >= 3:
        v_pert = [list(row) for row in v]
        for col in range(len(v_pert[0])):
            v_pert[-1][col] += 100.0
        pert_out = _tiled_online_flash_attention(q, k, v_pert, scale=scale, causal=True, block_c=block_c, omit_rescale=omit_rescale)
        future_leak = max(abs(pert_out[i][col] - flash_out[i][col]) for i in range(n - 1) for col in range(len(v[0])))

    if max_diff > 1e-8:
        return {
            "format": FORMAT_FLASH_ATTN,
            "status": "rejected",
            "reason": "tiled_online_rescaling_mismatch_with_materialized_attention",
            "max_output_diff": max_diff,
            "mean_entropy": mean_entropy,
            "dot_variance": dot_var,
            "causal_future_leak": future_leak,
            "provenance": {"source": "request"},
        }
    if scale_mode == "unscaled" and d_k >= 16 and mean_entropy < 0.35:
        return {
            "format": FORMAT_FLASH_ATTN,
            "status": "rejected",
            "reason": "unscaled_dot_product_variance_collapses_attention_entropy",
            "max_output_diff": max_diff,
            "mean_entropy": mean_entropy,
            "dot_variance": dot_var,
            "expected_unscaled_variance": float(d_k),
            "provenance": {"source": "request"},
        }

    return {
        "format": FORMAT_FLASH_ATTN,
        "status": "ready",
        "seq_len": n,
        "d_k": d_k,
        "block_c": block_c,
        "scale_mode": scale_mode,
        "causal": causal,
        "max_output_diff": max_diff,
        "mean_entropy": mean_entropy,
        "dot_variance": dot_var,
        "causal_future_leak": future_leak,
        "output": flash_out,
        "provenance": {"source": "request"},
    }


def run_g5_3_triplet() -> Dict[str, Any]:
    """Pos (scaled FlashAttention matches exact & stays high-entropy) / Neg (unscaled/broken tiling) / Placebo V1 (causal)."""
    pos_res = flash_attention({"seq_len": 12, "d_k": 48, "d_v": 8, "block_c": 3, "scale_mode": "sqrt_dk", "causal": True, "seed": 53})
    neg_unscaled = flash_attention({"seq_len": 12, "d_k": 48, "d_v": 8, "block_c": 3, "scale_mode": "unscaled", "causal": True, "seed": 53})
    neg_broken_tile = flash_attention({"seq_len": 12, "d_k": 16, "d_v": 8, "block_c": 3, "omit_online_rescale": True, "seed": 53})
    v1_leak = pos_res["causal_future_leak"]
    reuse_res = flash_attention({"seq_len": 15, "d_k": 64, "d_v": 6, "block_c": 4, "scale_mode": "sqrt_dk", "causal": False, "seed": 97})

    score = score_claim_triplet(
        paper_id="G5.3",
        claim="Block-tiled online FlashAttention with 1/sqrt(d_k) temperature exactly reproduces materialized attention while preventing dot-product entropy collapse",
        pos_ok=(pos_res["status"] == "ready" and pos_res["max_output_diff"] < 1e-12 and pos_res["mean_entropy"] > 0.8),
        pos_error=pos_res["max_output_diff"],
        pos_tolerance=1e-10,
        neg_status=neg_unscaled["status"] if neg_broken_tile["status"] == "rejected" else "ready",
        placebo_kind="V3",
        placebo_effect=v1_leak,
        placebo_tolerance=1e-12,
        placebo_tolerance_source=(
            "the causal mask blocks every future token, so the leakage is the float64 floor "
            "(2.22e-16) of an O(1) logit; a non-causal tiling would leak O(1) -- 1e12 times this "
            "tolerance"
        ),
        reuse_ok=(reuse_res["status"] == "ready" and reuse_res["max_output_diff"] < 1e-12),
        precision_level="P1",
        details={"pos": {k: v for k, v in pos_res.items() if k != "output"}, "neg_unscaled": neg_unscaled, "neg_broken_tile": neg_broken_tile, "placebo_causal_leak": v1_leak, "reuse": {k: v for k, v in reuse_res.items() if k != "output"}},
    )
    return {"cases": {"pos": pos_res, "neg": neg_unscaled, "neg_broken_tile": neg_broken_tile, "placebo": {"causal_future_leak": v1_leak}, "reuse": reuse_res}, "scores": score}


__all__ = [
    "FORMAT_FLASH_ATTN",
    "FORMAT_LORA",
    "FORMAT_SCALING",
    "chinchilla_loss",
    "flash_attention",
    "lora_adaptation",
    "run_g5_1_triplet",
    "run_g5_2_triplet",
    "run_g5_3_triplet",
    "scaling_laws",
]
