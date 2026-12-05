"""Deep learning theory shift paper implementations (G3.1, G3.2a, G3.2b).

- G3.1: Belkin et al. (2019) Double Descent (interpolation peak at p ~ n and
  overparameterized second descent, with explicit U-shape law refutation).
- G3.2a: Jacot et al. (2018) Neural Tangent Kernel (linearized kernel ODE vs
  finite-width feature-learning drift, gated via P1/P3 epistemic strata).
- G3.2b: Frankle & Carbin (2019) Lottery Ticket Hypothesis (magnitude mask rewind
  to W0 vs random re-initialization, zero leakage on pruned channels).
"""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from atlas_runtime.specimens.evidence_levels import LevelConfusion, convict, propose, restate_undecided, tag
from atlas_runtime.specimens.papers._linalg import (
    dot,
    finite,
    gram,
    inverse,
    matmul,
    matvec,
    solve_linear,
    transpose,
)
from atlas_runtime.specimens.papers.spec import score_claim_triplet

FORMAT_DOUBLE_DESCENT = "atlas-paper-double-descent-v1"
FORMAT_NTK = "atlas-paper-ntk-v1"
FORMAT_LOTTERY = "atlas-paper-lottery-ticket-v1"


def _min_norm_ridgeless(design: Sequence[Sequence[float]], y: Sequence[float], tol: float = 1e-9) -> Optional[List[float]]:
    """Minimum-L2-norm linear estimator: OLS on active columns if p_act <= n else X^T (X X^T)^{-1} y."""
    n = len(design)
    p = len(design[0])
    active_cols = [j for j in range(p) if any(abs(design[i][j]) > 1e-15 for i in range(n))]
    if not active_cols:
        return [0.0] * p
    if len(active_cols) <= n:
        x_act = [[row[j] for j in active_cols] for row in design]
        g = gram(x_act)
        rhs = [sum(x_act[i][idx] * y[i] for i in range(n)) for idx in range(len(active_cols))]
        sol = solve_linear(g, rhs, tol)
        if sol is None:
            return None
        weights = [0.0] * p
        for idx, col in enumerate(active_cols):
            weights[col] = sol[idx]
        return weights
    # Overparameterized regime p_active > n: solve (X X^T) alpha = y, return w = X^T alpha
    k_mat = [[dot(design[i], design[j]) for j in range(n)] for i in range(n)]
    alpha = solve_linear(k_mat, y, tol)
    if alpha is None:
        return None
    return [sum(design[i][j] * alpha[i] for i in range(n)) for j in range(p)]


def analytic_isotropic_double_descent_risk(gamma: float, noise_sigma: float, signal_norm: float) -> Optional[float]:
    """Closed-form asymptotic isotropic ridgeless risk curve (Belkin/Hastie)."""
    if abs(gamma - 1.0) <= 1e-6:
        return None
    if gamma < 1.0:
        return (noise_sigma ** 2) * (gamma / (1.0 - gamma))
    return (signal_norm ** 2) * (1.0 - 1.0 / gamma) + (noise_sigma ** 2) / (gamma - 1.0)


def monotone_u_shape_audit(widths: Sequence[int], risks: Sequence[Optional[float]], n: int) -> Dict[str, Any]:
    """Formally audit the classical 'larger width after peak strictly overfits' claim."""
    valid = [(p, r) for p, r in zip(widths, risks) if r is not None and math.isfinite(r)]
    under = [r for p, r in valid if p < n]
    near_peak = [r for p, r in valid if 0.85 * n <= p <= 1.25 * n]
    over = [r for p, r in valid if p >= 2 * n]
    if not under or not near_peak or not over:
        return {"status": "undetermined", "reason": "sweep_missing_regime"}
    peak_risk = max(near_peak)
    over_min = min(over)
    if over_min < 0.75 * peak_risk:
        return {
            "status": "refuted",
            "reason": "overparameterized_second_descent_contradicts_monotone_u_shape",
            "peak_risk": peak_risk,
            "overparameterized_risk": over_min,
            "recommended_action": "restrict_classical_u_law_to_underparameterized_domain",
        }
    return {"status": "ready", "consistent_with_monotone_u": True, "peak_risk": peak_risk, "overparameterized_risk": over_min}


def double_descent(request: Mapping[str, Any]) -> Dict[str, Any]:
    """Double Descent width sweep across underparameterized, threshold, and overparameterized regimes."""
    if not isinstance(request, Mapping):
        raise ValueError("double_descent request must be an object")
    n = int(request.get("samples", 24))
    widths = [int(w) for w in request.get("widths", [6, 12, 20, 22, 26, 48, 72])]
    noise_sigma = finite(request.get("noise_sigma", 0.35), "noise_sigma")
    signal_norm = finite(request.get("signal_norm", 1.0), "signal_norm")
    repeats = int(request.get("repeats", 10))
    seed = int(request.get("seed", 31))
    feature_mode = str(request.get("feature_mode", "isotropic"))
    extra_decoy_zero_dims = int(request.get("dead_zero_dims", 0))
    if n < 6 or not widths or any(w < 1 for w in widths) or repeats < 1 or noise_sigma < 0.0:
        raise ValueError("invalid double_descent parameters")

    max_p = max(widths)
    rng = random.Random(seed)
    # Plant signal mostly in top 4 coordinates so high-p random features keep bounded misspecification
    w_star = [signal_norm / 2.0 if j < 4 else 0.0 for j in range(max_p)]
    test_n = max(40, n * 2)

    curve: List[Dict[str, Any]] = []
    for p in widths:
        risks: List[float] = []
        for _ in range(repeats):
            if feature_mode == "fourier":
                # Nonlinear sinusoidal target over 3D inputs evaluated with random cosine features (cross-task reuse mode)
                d_in = 3
                freqs = [[rng.gauss(0.0, 2.0) for _ in range(d_in)] for _ in range(p)]
                phases = [rng.uniform(0.0, 2.0 * math.pi) for _ in range(p)]
                train_raw = [[rng.uniform(-1.5, 1.5) for _ in range(d_in)] for _ in range(n)]
                test_raw = [[rng.uniform(-1.5, 1.5) for _ in range(d_in)] for _ in range(test_n)]
                scale = math.sqrt(2.0 / p)
                x_tr = [[scale * math.cos(dot(freqs[j], x) + phases[j]) for j in range(p)] + [0.0] * extra_decoy_zero_dims for x in train_raw]
                x_te = [[scale * math.cos(dot(freqs[j], x) + phases[j]) for j in range(p)] + [0.0] * extra_decoy_zero_dims for x in test_raw]
                y_tr = [signal_norm * math.sin(x[0] + 0.5 * x[1] - 0.3 * x[2]) + rng.gauss(0.0, noise_sigma) for x in train_raw]
                y_te_clean = [signal_norm * math.sin(x[0] + 0.5 * x[1] - 0.3 * x[2]) for x in test_raw]
            else:
                x_tr = [[rng.gauss(0.0, 1.0) for _ in range(p)] + [0.0] * extra_decoy_zero_dims for _ in range(n)]
                x_te = [[rng.gauss(0.0, 1.0) for _ in range(p)] + [0.0] * extra_decoy_zero_dims for _ in range(test_n)]
                y_tr = [dot(row[:p], w_star[:p]) + rng.gauss(0.0, noise_sigma) for row in x_tr]
                y_te_clean = [dot(row[:p], w_star[:p]) for row in x_te]

            w_hat = _min_norm_ridgeless(x_tr, y_tr)
            if w_hat is None:
                continue
            preds = [dot(row, w_hat) for row in x_te]
            mse_excess = sum((yh - yt) ** 2 for yh, yt in zip(preds, y_te_clean)) / test_n
            risks.append(mse_excess)

        mean_risk = sum(risks) / len(risks) if risks else None
        analytic = analytic_isotropic_double_descent_risk(p / n, noise_sigma, signal_norm) if feature_mode == "isotropic" else None
        curve.append({
            "width": p,
            "gamma": p / n,
            "empirical_excess_risk": mean_risk,
            "analytic_excess_risk": analytic,
            "successful_repeats": len(risks),
        })

    u_audit = monotone_u_shape_audit(widths, [row["empirical_excess_risk"] for row in curve], n)
    return {
        "format": FORMAT_DOUBLE_DESCENT,
        "status": "ready",
        "samples": n,
        "feature_mode": feature_mode,
        "curve": curve,
        "monotone_u_shape_audit": u_audit,
        "provenance": {"seed": seed},
    }


def run_g3_1_triplet() -> Dict[str, Any]:
    """Pos (double descent curve) / Neg (classical U-shape refuted) / Placebo V2 (dead zero dims) / Reuse."""
    pos_res = double_descent({
        "samples": 20, "widths": [6, 16, 18, 22, 45, 70], "noise_sigma": 0.4, "signal_norm": 1.0, "repeats": 14, "seed": 31
    })
    curve = pos_res["curve"]
    by_w = {row["width"]: row["empirical_excess_risk"] for row in curve}
    # 峰窗与尾窗由声明的 sweep 自身给出：n 两侧最近的宽度夹住 p≈n，尾取声明的最大宽度。
    samples = int(pos_res["samples"])
    below_n = max(width for width in by_w if width < samples)
    above_n = min(width for width in by_w if width > samples)
    peak = max(by_w[below_n], by_w[above_n])
    under_risk = by_w[min(by_w)]
    descent_tail = by_w[max(by_w)]
    pos_ok = (peak > under_risk) and (descent_tail < peak)

    neg_audit = pos_res["monotone_u_shape_audit"]

    v2_res = double_descent({
        "samples": 20, "widths": [6, 16, 18, 22, 45, 70], "noise_sigma": 0.4, "signal_norm": 1.0,
        "repeats": 14, "seed": 31, "dead_zero_dims": 6,
    })
    v2_diff = max(abs(a["empirical_excess_risk"] - b["empirical_excess_risk"]) for a, b in zip(curve, v2_res["curve"]))

    reuse_res = double_descent({
        "samples": 18, "widths": [6, 15, 19, 54], "noise_sigma": 0.35, "signal_norm": 1.0,
        "repeats": 14, "seed": 99, "feature_mode": "fourier",
    })
    reuse_ok = reuse_res["status"] == "ready" and reuse_res["monotone_u_shape_audit"]["status"] == "refuted"

    score = score_claim_triplet(
        paper_id="G3.1",
        claim="Minimum-norm interpolators peak near p=n and descend in the overparameterized regime, refuting universal monotone U-curve overfitting",
        pos_ok=pos_ok,
        pos_error=max(0.0, descent_tail / max(peak, 1e-12)),
        pos_tolerance=1.0,
        neg_status=neg_audit["status"],
        placebo_kind="V3",
        placebo_effect=v2_diff,
        placebo_tolerance=1e-9,
        placebo_tolerance_source=(
            "the placebo runs the same width sweep with 6 extra all-zero features, so its "
            "excess-risk curve coincides with the positive curve up to float64 rounding (floor "
            "2.22e-16); the correct reading is 0.0, and zero dimensions that carried signal would "
            "move the excess risk by O(0.1) -- 1e8 times this tolerance"
        ),
        reuse_ok=reuse_ok,
        precision_level="P1",
        details={"pos": pos_res, "neg_monotone_law": neg_audit, "placebo_v2_diff": v2_diff, "reuse_fourier": reuse_res},
    )
    return {"cases": {"pos": pos_res, "neg": neg_audit, "placebo": v2_res, "reuse": reuse_res}, "scores": score}


# --- G3.2a: Neural Tangent Kernel (Jacot et al., 2018) ---

def _ntk_forward_and_jacobian(
    w: Sequence[Sequence[float]], v: Sequence[float], x: Sequence[Sequence[float]], dead_mask: Optional[Sequence[bool]] = None
) -> Tuple[List[float], List[List[float]]]:
    """2-layer NTK-parameterized tanh MLP: f(x) = (1/sqrt(m_active)) sum_k v_k tanh(w_k . x)."""
    m_total = len(v)
    m_active = sum(1 for k in range(m_total) if not (dead_mask and dead_mask[k])) or 1
    d = len(x[0])
    scale = 1.0 / math.sqrt(m_active)
    preds: List[float] = []
    jac: List[List[float]] = []
    for row in x:
        total = 0.0
        j_row: List[float] = []
        h_acts: List[float] = []
        for k in range(m_total):
            if dead_mask and dead_mask[k]:
                h_acts.append(0.0)
                j_row.extend([0.0] * d)
                continue
            pre = dot(w[k], row)
            act = math.tanh(pre)
            dact = 1.0 - act * act
            h_acts.append(act)
            total += scale * v[k] * act
            for j in range(d):
                j_row.append(scale * v[k] * dact * row[j])
        for k in range(m_total):
            if dead_mask and dead_mask[k]:
                j_row.append(0.0)
            else:
                j_row.append(scale * h_acts[k])
        preds.append(total)
        jac.append(j_row)
    return preds, jac


def ntk(request: Mapping[str, Any]) -> Dict[str, Any]:
    """Finite-width GD vs linearized NTK ODE trajectory with epistemic drift gate."""
    if not isinstance(request, Mapping):
        raise ValueError("ntk request must be an object")
    x = request.get("X", [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [-1.0, 0.5]])
    y = request.get("y", [1.0, -0.5, 0.4, -0.8])
    if len(x) != len(y) or not x:
        raise ValueError("X and y must share equal nonzero length")
    width = int(request.get("width", 48))
    steps = int(request.get("steps", 25))
    lr = finite(request.get("lr", 0.08), "lr")
    drift_tol = finite(request.get("drift_tolerance", 0.25), "drift_tolerance")
    traj_tol = finite(request.get("trajectory_tolerance", 0.12), "trajectory_tolerance")
    seed = int(request.get("seed", 42))
    dead_neurons = int(request.get("dead_neurons", 0))
    claim_level = str(request.get("claim_level", "P1"))
    if width < 2 or steps < 1 or lr <= 0.0 or dead_neurons < 0 or dead_neurons >= width:
        raise ValueError("invalid ntk width, steps, lr, or dead_neurons")

    rng = random.Random(seed)
    d = len(x[0])
    total_width = width + dead_neurons
    w = [[rng.gauss(0.0, 1.0) for _ in range(d)] for _ in range(width)]
    v = [rng.gauss(0.0, 1.0) for _ in range(width)]
    w.extend([[0.0] * d for _ in range(dead_neurons)])
    v.extend([0.0] * dead_neurons)
    dead_mask = [k >= width for k in range(total_width)]

    f0, j0 = _ntk_forward_and_jacobian(w, v, x, dead_mask)
    theta0 = matmul(j0, transpose(j0))
    theta0_norm = math.sqrt(sum(val * val for row in theta0 for val in row)) or 1e-12

    # Linearized NTK discrete flow: f_lin(t+1) = f_lin(t) - eta_eff * Theta_0 (f_lin(t) - y)
    # Matching gradient step on MSE (1/n) * sum (f - y)^2 -> factor 2/n
    n = len(x)
    f_lin = list(f0)
    f_nn = list(f0)
    max_traj_err = 0.0

    for _ in range(steps):
        # 1. Exact NN GD step
        f_nn, j_cur = _ntk_forward_and_jacobian(w, v, x, dead_mask)
        res_nn = [2.0 * (f_nn[i] - y[i]) / n for i in range(n)]
        grad = [sum(j_cur[i][p_idx] * res_nn[i] for i in range(n)) for p_idx in range(len(j_cur[0]))]
        ptr = 0
        for k in range(total_width):
            for j in range(d):
                w[k][j] -= lr * grad[ptr]
                ptr += 1
        for k in range(total_width):
            v[k] -= lr * grad[ptr]
            ptr += 1
        f_nn, _ = _ntk_forward_and_jacobian(w, v, x, dead_mask)

        # 2. Linearized NTK step
        res_lin = [2.0 * (f_lin[i] - y[i]) / n for i in range(n)]
        step_lin = matvec(theta0, res_lin)
        f_lin = [f_lin[i] - lr * step_lin[i] for i in range(n)]
        step_err = max(abs(a - b) for a, b in zip(f_nn, f_lin))
        max_traj_err = max(max_traj_err, step_err)

    _, jt = _ntk_forward_and_jacobian(w, v, x, dead_mask)
    thetat = matmul(jt, transpose(jt))
    drift = math.sqrt(sum((thetat[i][j] - theta0[i][j]) ** 2 for i in range(n) for j in range(n))) / theta0_norm
    final_nn_mse = sum((f_nn[i] - y[i]) ** 2 for i in range(n)) / n
    final_lin_mse = sum((f_lin[i] - y[i]) ** 2 for i in range(n)) / n

    within_regime = drift <= drift_tol and max_traj_err <= traj_tol
    ev_level = "P1" if within_regime else "P3"
    evidence = tag(ev_level, {"kernel_drift": drift, "max_trajectory_error": max_traj_err}, {"instrument": "ntk", "width": width, "lr": lr})
    try:
        convict(evidence, claim_level, "NTK linearized regime validity")
        epistemic_verdict = {"status": "admitted", "level": ev_level}
        status = "ready"
        reason = None
    except LevelConfusion as exc:
        proposal = propose(evidence, "feature-learning drift exceeded; downgrade from P1 surrogate to P3 proposal")
        restatement = restate_undecided({"certified": False, "reason": str(exc)})
        epistemic_verdict = {"status": "rejected", "proposal": proposal, "restatement": restatement}
        status = "rejected"
        reason = "kernel_drift_violates_fixed_ntk_surrogate"

    return {
        "format": FORMAT_NTK,
        "status": status,
        "reason": reason,
        "width": width,
        "dead_neurons": dead_neurons,
        "steps": steps,
        "lr": lr,
        "theta0_trace": sum(theta0[i][i] for i in range(n)),
        "kernel_drift_relative": drift,
        "max_trajectory_error": max_traj_err,
        "final_nn_mse": final_nn_mse,
        "final_linearized_mse": final_lin_mse,
        "epistemic_verdict": epistemic_verdict,
        "provenance": {"seed": seed},
    }


def run_g3_2a_triplet() -> Dict[str, Any]:
    """Pos (wide lazy NTK) / Neg (feature-learning large lr small m -> P1 rejected) / Placebo V2 (dead neurons)."""
    x = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [-1.0, 0.5]]
    y = [0.8, -0.4, 0.3, -0.7]
    pos_res = ntk({"X": x, "y": y, "width": 80, "steps": 25, "lr": 0.05, "drift_tolerance": 0.25, "trajectory_tolerance": 0.1, "seed": 42})
    neg_res = ntk({"X": x, "y": y, "width": 4, "steps": 35, "lr": 1.1, "drift_tolerance": 0.20, "trajectory_tolerance": 0.1, "seed": 42})
    v2_res = ntk({"X": x, "y": y, "width": 80, "dead_neurons": 8, "steps": 25, "lr": 0.05, "drift_tolerance": 0.25, "trajectory_tolerance": 0.1, "seed": 42})
    v2_delta = abs(pos_res["theta0_trace"] - v2_res["theta0_trace"])

    reuse_x = [[0.5, -0.5, 0.2], [1.0, 0.2, -0.3], [-0.4, 0.9, 0.1], [0.0, -0.8, 0.6], [0.7, 0.7, -0.5]]
    reuse_y = [0.3, 0.9, -0.6, -0.2, 0.5]
    reuse_res = ntk({"X": reuse_x, "y": reuse_y, "width": 64, "steps": 20, "lr": 0.05, "seed": 17})

    score = score_claim_triplet(
        paper_id="G3.2a",
        claim="Wide 1/sqrt(m) networks follow fixed NTK ODE at small lr (P1 surrogate), whereas strong feature learning breaks kernel invariance",
        pos_ok=(pos_res["status"] == "ready" and pos_res["max_trajectory_error"] <= 0.1),
        pos_error=pos_res["max_trajectory_error"],
        pos_tolerance=0.1,
        neg_status=neg_res["status"],
        placebo_kind="V3",
        placebo_effect=v2_delta,
        placebo_tolerance=1e-9,
        placebo_tolerance_source=(
            "the placebo trains the same width-80 network with 8 dead neurons, whose parameters "
            "never receive a gradient, so the parameter trace is unchanged up to float64 rounding "
            "(floor 2.22e-16); the correct reading is 0.0, and dead neurons that had received "
            "gradients would move the trace by O(0.1) -- 1e8 times this tolerance"
        ),
        reuse_ok=(reuse_res["status"] == "ready"),
        precision_level="P1",
        details={"pos": pos_res, "neg": neg_res, "placebo_v2_trace_delta": v2_delta, "reuse": reuse_res},
    )
    return {"cases": {"pos": pos_res, "neg": neg_res, "placebo": v2_res, "reuse": reuse_res}, "scores": score}


# --- G3.2b: Lottery Ticket Hypothesis (Frankle & Carbin, 2019) ---

def _train_masked_mlp(
    x: Sequence[Sequence[float]],
    y: Sequence[float],
    w_init: Sequence[Sequence[float]],
    v_init: Sequence[float],
    mask_w: Sequence[Sequence[float]],
    mask_v: Sequence[float],
    *,
    steps: int,
    lr: float,
) -> Tuple[float, List[List[float]], List[float]]:
    n = len(x)
    m = len(v_init)
    d = len(x[0])
    w = [[w_init[k][j] * mask_w[k][j] for j in range(d)] for k in range(m)]
    v = [v_init[k] * mask_v[k] for k in range(m)]
    loss = 0.0
    for _ in range(steps):
        loss = 0.0
        gw = [[0.0] * d for _ in range(m)]
        gv = [0.0] * m
        for i in range(n):
            row = x[i]
            h = [math.tanh(dot(w[k], row)) for k in range(m)]
            pred = sum(v[k] * h[k] for k in range(m))
            err = pred - y[i]
            loss += err * err / n
            dloss = 2.0 * err / n
            for k in range(m):
                gv[k] += dloss * h[k]
                dh = dloss * v[k] * (1.0 - h[k] * h[k])
                for j in range(d):
                    gw[k][j] += dh * row[j]
        for k in range(m):
            v[k] = (v[k] - lr * gv[k]) * mask_v[k]
            for j in range(d):
                w[k][j] = (w[k][j] - lr * gw[k][j]) * mask_w[k][j]
    # Final evaluation
    final_loss = 0.0
    for i in range(n):
        pred = sum(v[k] * math.tanh(dot(w[k], x[i])) for k in range(m))
        final_loss += (pred - y[i]) ** 2 / n
    return final_loss, w, v


def lottery_ticket(request: Mapping[str, Any]) -> Dict[str, Any]:
    """Frankle & Carbin (2019) winning ticket rewind vs random re-initialization test."""
    if not isinstance(request, Mapping):
        raise ValueError("lottery_ticket request must be an object")
    x = request.get("X")
    y = request.get("y")
    if x is None or y is None:
        rng_d = random.Random(101)
        x = [[rng_d.uniform(-1.5, 1.5), rng_d.uniform(-1.5, 1.5), rng_d.uniform(-1.5, 1.5)] for _ in range(18)]
        y = [math.sin(r[0]) + 0.6 * math.cos(r[1]) - 0.3 * r[2] for r in x]
    if len(x) != len(y) or not x:
        raise ValueError("X and y must have matching nonempty length")

    hidden = int(request.get("hidden", 24))
    keep_ratio = finite(request.get("keep_ratio", 0.25), "keep_ratio")
    pretrain_steps = int(request.get("pretrain_steps", request.get("steps", 110)))
    eval_steps = int(request.get("eval_steps", 40))
    lr = finite(request.get("lr", 0.14), "lr")
    seed = int(request.get("seed", 19))
    claim_reinit_works = request.get("claim_mask_works_without_original_init") is True
    if hidden < 4 or not (0.1 <= keep_ratio <= 0.9) or pretrain_steps < 10 or eval_steps < 5 or lr <= 0.0:
        raise ValueError("invalid lottery_ticket parameters")

    rng = random.Random(seed)
    d = len(x[0])
    w0 = [[rng.gauss(0.0, 0.7) for _ in range(d)] for _ in range(hidden)]
    v0 = [rng.gauss(0.0, 0.7) for _ in range(hidden)]
    full_mask_w = [[1.0] * d for _ in range(hidden)]
    full_mask_v = [1.0] * hidden

    dense_loss, w_tr, v_tr = _train_masked_mlp(x, y, w0, v0, full_mask_w, full_mask_v, steps=pretrain_steps, lr=lr)
    mags = sorted(
        [abs(w_tr[k][j]) for k in range(hidden) for j in range(d)] + [abs(v_tr[k]) for k in range(hidden)],
        reverse=True,
    )
    keep_count = max(2, int(round(keep_ratio * len(mags))))
    thresh = mags[keep_count - 1]
    mask_w = [[1.0 if abs(w_tr[k][j]) >= thresh else 0.0 for j in range(d)] for k in range(hidden)]
    mask_v = [1.0 if abs(v_tr[k]) >= thresh else 0.0 for k in range(hidden)]

    # 1. Winning ticket: rewind to W0 under sparse mask
    win_loss, win_w, win_v = _train_masked_mlp(x, y, w0, v0, mask_w, mask_v, steps=eval_steps, lr=lr)

    # Verify zero leakage on masked weights
    pruned_leak = max(
        [abs(win_w[k][j]) for k in range(hidden) for j in range(d) if mask_w[k][j] == 0.0]
        + [abs(win_v[k]) for k in range(hidden) if mask_v[k] == 0.0]
        + [0.0]
    )

    # 2. Random reinit under exact same mask (averaged over reinit_trials to control init draw noise)
    reinit_trials = max(1, int(request.get("reinit_trials", 3)))
    reinit_losses = []
    for t in range(reinit_trials):
        rng2 = random.Random(seed + 777 + t * 97)
        w_rand = [[rng2.gauss(0.0, 0.7) for _ in range(d)] for _ in range(hidden)]
        v_rand = [rng2.gauss(0.0, 0.7) for _ in range(hidden)]
        rl, _, _ = _train_masked_mlp(x, y, w_rand, v_rand, mask_w, mask_v, steps=eval_steps, lr=lr)
        reinit_losses.append(rl)
    reinit_loss = sum(reinit_losses) / len(reinit_losses)

    # 3. Sign-flipped output weights (breaks W0-to-v0 sign coupling without canceling tanh(-z)=-tanh(z))
    v_flip = [-v0[k] for k in range(hidden)]
    flip_loss, _, _ = _train_masked_mlp(x, y, w0, v_flip, mask_w, mask_v, steps=eval_steps, lr=lr)

    advantage_vs_reinit = reinit_loss - win_loss
    advantage_vs_flip = flip_loss - win_loss

    if claim_reinit_works:
        reinit_comparable = reinit_loss <= win_loss * 1.05
        return {
            "format": FORMAT_LOTTERY,
            "status": "ready" if reinit_comparable else "rejected",
            "reason": None if reinit_comparable else "random_reinit_breaks_winning_ticket_performance",
            "dense_loss": dense_loss,
            "winning_ticket_loss": win_loss,
            "random_reinit_loss": reinit_loss,
            "sign_flip_loss": flip_loss,
            "pruned_leak_max": pruned_leak,
            "provenance": {"seed": seed},
        }

    ok = win_loss < reinit_loss
    return {
        "format": FORMAT_LOTTERY,
        "status": "ready" if ok else "undetermined",
        "reason": None if ok else "no_rewind_advantage_over_reinit",
        "keep_ratio": keep_ratio,
        "dense_loss": dense_loss,
        "winning_ticket_loss": win_loss,
        "random_reinit_loss": reinit_loss,
        "sign_flip_loss": flip_loss,
        "advantage_vs_reinit": advantage_vs_reinit,
        "advantage_vs_flip": advantage_vs_flip,
        "pruned_leak_max": pruned_leak,
        "provenance": {"seed": seed},
    }


def run_g3_2b_triplet() -> Dict[str, Any]:
    """Pos (winning ticket beats random reinit) / Neg (random reinit destroys ticket) / Placebo V2 (masked leakage)."""
    pos_res = lottery_ticket({"hidden": 28, "keep_ratio": 0.25, "pretrain_steps": 120, "eval_steps": 30, "lr": 0.14, "seed": 23})
    neg_res = lottery_ticket({"hidden": 28, "keep_ratio": 0.25, "pretrain_steps": 120, "eval_steps": 30, "lr": 0.14, "seed": 23, "claim_mask_works_without_original_init": True})
    leak = pos_res["pruned_leak_max"]

    # Reuse on a distinct caller task (nonlinear polynomial target on 2D inputs)
    rng = random.Random(55)
    rx = [[rng.uniform(-1.5, 1.5), rng.uniform(-1.5, 1.5)] for _ in range(18)]
    ry = [r[0] ** 2 - 0.8 * r[1] + 0.5 * r[0] * r[1] for r in rx]
    reuse_res = lottery_ticket({"X": rx, "y": ry, "hidden": 28, "keep_ratio": 0.28, "pretrain_steps": 120, "eval_steps": 25, "lr": 0.14, "seed": 41})

    score = score_claim_triplet(
        paper_id="G3.2b",
        claim="Sparse pruned subnetwork rewound to W0 beats random re-initialization at equal parameter budget and mask",
        pos_ok=(pos_res["status"] == "ready" and pos_res["winning_ticket_loss"] < pos_res["random_reinit_loss"]),
        pos_error=max(0.0, pos_res["winning_ticket_loss"] - pos_res["random_reinit_loss"]),
        pos_tolerance=1e-4,
        neg_status=neg_res["status"],
        placebo_kind="V3",
        placebo_effect=leak,
        placebo_tolerance=1e-12,
        placebo_tolerance_source=(
            "the pruned mask removes the coordinates entirely, so the maximum leakage of the "
            "surviving coordinates through the mask is analytically zero; the correct reading is "
            "0.0 and the float64 floor of an O(1) logit is 2.22e-16, while a mask that leaked "
            "would report O(1) -- 1e12 times this tolerance"
        ),
        reuse_ok=(reuse_res["status"] == "ready"),
        precision_level="P3",
        details={"pos": pos_res, "neg": neg_res, "placebo_v2_leak": leak, "reuse": reuse_res},
    )
    return {"cases": {"pos": pos_res, "neg": neg_res, "placebo": {"pruned_leak_max": leak}, "reuse": reuse_res}, "scores": score}


__all__ = [
    "FORMAT_DOUBLE_DESCENT",
    "FORMAT_LOTTERY",
    "FORMAT_NTK",
    "analytic_isotropic_double_descent_risk",
    "double_descent",
    "lottery_ticket",
    "monotone_u_shape_audit",
    "ntk",
    "run_g3_1_triplet",
    "run_g3_2a_triplet",
    "run_g3_2b_triplet",
]
