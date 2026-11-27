"""Geman, Bienenstock & Doursat (1992) Bias/Variance decomposition operators.

Supports two complementary analyses without PY-7 unowned schema strings:
1. ``evaluate``: fixed-design analytic bias-variance with equicorrelated response
   noise ``source_correlation`` (rho), refusing singular systems without zero-padding.
2. ``resampling_evaluate``: training-set resampling decomposition across random
   draws ``D_m`` (supporting ``noise_sigma == 0`` deterministic targets, demonstrating
   non-zero estimator variance purely from finite training-set variation, and auditing
   effective replicate correlation when training sources are reused/replicated).
"""

from __future__ import annotations

import math
import random
from typing import Any, Callable, Dict, List, Mapping, Sequence, Tuple

from atlas_runtime.specimens.papers._linalg import (
    finite,
    gram,
    inverse,
    solve_linear,
    validate_matrix,
    validate_vector,
)

FORMAT_BV = "atlas-paper-bias-variance-v1"
FORMAT_BV_RESAMPLING = "atlas-paper-bias-variance-resampling-v1"


def evaluate(request: Mapping[str, Any]) -> Dict[str, Any]:
    """Fixed-design analytic Bias^2 + Variance + Irreducible Noise decomposition."""
    x = validate_matrix(request.get("X"), "X")
    beta = validate_vector(request.get("beta"), len(x[0]), "beta")
    sigma = finite(request.get("noise_sigma", 0.0), "noise_sigma")
    rho = finite(request.get("source_correlation", 0.0), "source_correlation")
    lam = finite(request.get("ridge_lambda", 0.0), "ridge_lambda")
    if sigma < 0 or lam < 0 or not -1.0 <= rho <= 1.0:
        raise ValueError("noise_sigma/lambda must be nonnegative and source_correlation in [-1,1]")

    n, p = len(x), len(beta)
    g = gram(x)
    for i in range(p):
        g[i][i] += lam
    inv = inverse(g)
    if inv is None:
        return {"format": FORMAT_BV, "status": "undetermined", "reason": "singular_regularized_gram"}

    hat = [
        [sum(x[r][i] * inv[i][j] * x[c][j] for i in range(p) for j in range(p)) for c in range(n)]
        for r in range(n)
    ]
    y_true = [sum(x[c][j] * beta[j] for j in range(p)) for c in range(n)]
    bias = [sum((hat[r][c] - (1.0 if r == c else 0.0)) * y_true[c] for c in range(n)) for r in range(n)]
    bias_sq = sum(value * value for value in bias) / n
    covariance = [[sigma * sigma * (rho + (1.0 - rho if i == j else 0.0)) for j in range(n)] for i in range(n)]
    variance = sum(
        hat[r][i] * covariance[i][j] * hat[r][j]
        for r in range(n) for i in range(n) for j in range(n)
    ) / n
    irreducible = sigma * sigma
    return {
        "format": FORMAT_BV,
        "status": "ready",
        "assumptions": {"fixed_design": True, "gaussian_response_noise": True, "source_correlation": rho},
        "bias_squared": bias_sq,
        "variance": variance,
        "irreducible_noise": irreducible,
        "expected_prediction_error": bias_sq + variance + irreducible,
        "provenance": {
            "design_source": "request",
            "truth_source": "request",
            "source_correlation": rho,
        },
    }


def _poly_features(x: float, degree: int) -> List[float]:
    return [x ** power for power in range(degree + 1)]


def _fit_poly_ridge(xs: Sequence[float], ys: Sequence[float], degree: int, lam: float) -> Optional[List[float]]:
    design = [_poly_features(x, degree) for x in xs]
    g = gram(design)
    for idx in range(len(g)):
        g[idx][idx] += lam
    rhs = [sum(design[i][col] * ys[i] for i in range(len(xs))) for col in range(degree + 1)]
    return solve_linear(g, rhs)


def _predict_knn(train_x: Sequence[float], train_y: Sequence[float], x_eval: float, k: int) -> float:
    nearest = sorted(zip(train_x, train_y), key=lambda pair: abs(pair[0] - x_eval))[:k]
    return sum(y for _, y in nearest) / len(nearest)


def resampling_evaluate(request: Mapping[str, Any]) -> Dict[str, Any]:
    """Random training-set resampling Bias/Variance dilemma (Geman et al., 1992).

    Evaluates estimator predictions across Monte Carlo training sets drawn from a
    caller-supplied or analytic target ``f*(x)``. Explicitly demonstrates:
    1. Zero response noise (``noise_sigma=0``) still produces non-zero estimator
       variance whenever training draws vary and the learner does not exactly interpolate
       with zero misspecification or has limited samples.
    2. Replicated/reused training draws (``replicated_source=True`` or ``source_correlation > 0``)
       preserve replicate dependence and compute effective sample count ``N_eff``.
    """
    train_size = int(request.get("train_size", 8))
    repeats = int(request.get("repeats", 24))
    noise_sigma = finite(request.get("noise_sigma", 0.0), "noise_sigma")
    source_corr = finite(request.get("source_correlation", 0.0), "source_correlation")
    replicated_source = request.get("replicated_source") is True
    if replicated_source and "source_correlation" not in request:
        source_corr = 1.0
    if train_size < 2 or repeats < 2 or noise_sigma < 0.0 or not 0.0 <= source_corr <= 1.0:
        raise ValueError("require train_size>=2, repeats>=2, noise_sigma>=0, source_correlation in [0,1]")

    estimator_kind = str(request.get("estimator_kind", "poly_ridge"))
    if estimator_kind not in {"poly_ridge", "knn"}:
        raise ValueError(f"unsupported estimator_kind {estimator_kind!r}")
    degree = int(request.get("degree", 3))
    ridge_lambda = finite(request.get("ridge_lambda", 1e-4), "ridge_lambda")
    k_neighbors = int(request.get("k_neighbors", 1))
    seed = int(request.get("seed", 17))
    if degree < 0 or ridge_lambda < 0.0 or k_neighbors < 1 or k_neighbors > train_size:
        raise ValueError("invalid estimator hyperparameters")

    eval_xs_raw = request.get("eval_xs")
    if eval_xs_raw is None:
        eval_xs = [-1.0 + 2.0 * idx / 20.0 for idx in range(21)]
    else:
        eval_xs = validate_vector(eval_xs_raw, name="eval_xs")

    if "target_values" in request:
        target_vals = validate_vector(request["target_values"], len(eval_xs), "target_values")
        target_fn: Callable[[float], float] = lambda x: _predict_knn(eval_xs, target_vals, x, 1)
    else:
        target_fn = lambda x: math.sin(math.pi * x)
        target_vals = [target_fn(x) for x in eval_xs]

    domain_xs = validate_vector(request["domain_xs"], name="domain_xs") if "domain_xs" in request else None
    rng = random.Random(seed)

    def draw_dataset(local_rng: random.Random) -> Tuple[List[float], List[float]]:
        if domain_xs is not None:
            xs = [local_rng.choice(domain_xs) for _ in range(train_size)]
        else:
            xs = [local_rng.uniform(-1.0, 1.0) for _ in range(train_size)]
        ys = [target_fn(x) + (local_rng.gauss(0.0, noise_sigma) if noise_sigma > 0.0 else 0.0) for x in xs]
        return xs, ys

    anchor_xs, anchor_ys = draw_dataset(rng)
    all_preds: List[List[float]] = []
    for rep_idx in range(repeats):
        if replicated_source or source_corr >= 1.0 - 1e-12:
            xs, ys = anchor_xs, anchor_ys
        elif source_corr > 0.0:
            # Convex probabilistic mixture between reused anchor draws and fresh draws
            fresh_xs, fresh_ys = draw_dataset(rng)
            xs, ys = [], []
            for idx in range(train_size):
                if rng.random() < source_corr:
                    xs.append(anchor_xs[idx])
                    ys.append(anchor_ys[idx])
                else:
                    xs.append(fresh_xs[idx])
                    ys.append(fresh_ys[idx])
        else:
            xs, ys = draw_dataset(rng)

        if estimator_kind == "poly_ridge":
            weights = _fit_poly_ridge(xs, ys, degree, ridge_lambda)
            if weights is None:
                return {"format": FORMAT_BV_RESAMPLING, "status": "undetermined", "reason": "singular_training_design"}
            preds = [sum(w * f for w, f in zip(weights, _poly_features(ex, degree))) for ex in eval_xs]
        else:
            preds = [_predict_knn(xs, ys, ex, k_neighbors) for ex in eval_xs]
        all_preds.append(preds)

    n_eval = len(eval_xs)
    mean_pred = [sum(all_preds[m][i] for m in range(repeats)) / repeats for i in range(n_eval)]
    bias_sq = sum((mean_pred[i] - target_vals[i]) ** 2 for i in range(n_eval)) / n_eval
    empirical_var = sum(
        sum((all_preds[m][i] - mean_pred[i]) ** 2 for m in range(repeats)) / repeats
        for i in range(n_eval)
    ) / n_eval
    irreducible = noise_sigma * noise_sigma

    # Effective independent replicate factor under shared-source equicorrelation rho:
    # Var(mean_M) = sigma_est^2 * (rho + (1 - rho) / M), vs naive i.i.d. sigma_est^2 / M.
    n_eff = repeats / (1.0 + (repeats - 1.0) * source_corr)
    mean_se_inflation = math.sqrt(repeats / max(n_eff, 1e-12))

    # Geman et al. (1992): if caller requests naive pooling across replicates without
    # correcting for replicate dependence (rho == 1), flag that naive uncertainty reduction fails.
    return {
        "format": FORMAT_BV_RESAMPLING,
        "status": "ready" if not (replicated_source and request.get("require_independent_draws") is True) else "rejected",
        "reason": "reused_identical_training_source" if (replicated_source and request.get("require_independent_draws") is True) else None,
        "estimator_kind": estimator_kind,
        "repeats": repeats,
        "train_size": train_size,
        "noise_sigma": noise_sigma,
        "source_correlation": source_corr,
        "replicated_source": replicated_source or source_corr >= 1.0 - 1e-12,
        "effective_independent_replicates": n_eff,
        "mean_estimator_se_inflation_factor": mean_se_inflation,
        "bias_squared": bias_sq,
        "variance": empirical_var,
        "irreducible_noise": irreducible,
        "expected_prediction_error": bias_sq + empirical_var + irreducible,
        "assumptions": {
            "fixed_design": False,
            "random_training_resampling": True,
            "zero_noise_still_allows_variance": True,
            "independent_replicates": (not replicated_source) and source_corr == 0.0,
        },
        "provenance": {
            "target": "request" if "target_values" in request else "sin(pi*x)",
            "seed": seed,
        },
    }


__all__ = ["FORMAT_BV", "FORMAT_BV_RESAMPLING", "evaluate", "resampling_evaluate"]
