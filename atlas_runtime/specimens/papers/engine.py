"""Hoerl & Kennard (1970) Ridge operator family over caller-supplied design matrices.

Computes OLS and ridge weights without silent zero-padding on singular systems
(returning named ``undetermined`` with condition-number diagnostics), alongside
exact Hoerl-Kennard parameter-space MSE and prediction-space bias-variance
decompositions.
"""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Mapping, Optional, Sequence

from atlas_runtime.specimens.papers._linalg import (
    finite,
    gram,
    inverse,
    matmul,
    matrix_rank,
    matvec,
    solve_linear,
    sym_eig_jacobi,
    validate_matrix,
    validate_vector,
)

ENGINE_FORMAT = "atlas-ridge-family-v1"
DEFAULT_LAMBDAS = (0.0, 0.1, 1.0)
DEFAULT_TOL = 1e-9
DEFAULT_REPEATS = 16


def _lambdas(raw: Any) -> List[float]:
    if raw is None:
        return list(DEFAULT_LAMBDAS)
    if not isinstance(raw, (list, tuple)) or not raw:
        raise ValueError("ridge_lambdas must be a nonempty list")
    values = sorted({finite(value, "ridge_lambda") for value in raw})
    if values[0] < 0.0:
        raise ValueError("ridge lambdas must be nonnegative")
    return values


def _cross(design: Sequence[Sequence[float]], labels: Sequence[float]) -> List[float]:
    width = len(design[0])
    values = [0.0] * width
    for row, label in zip(design, labels):
        for column in range(width):
            values[column] += row[column] * label
    return values


def _weights(design: Sequence[Sequence[float]], labels: Sequence[float], lam: float, tol: float) -> Optional[List[float]]:
    matrix = gram(design)
    if lam > 0.0:
        for index in range(len(matrix)):
            matrix[index][index] += lam
    return solve_linear(matrix, _cross(design, labels), tol)


def _mse(design: Sequence[Sequence[float]], labels: Sequence[float], weights: Sequence[float]) -> float:
    preds = matvec(design, weights)
    residuals = [label - pred for label, pred in zip(labels, preds)]
    return sum(v * v for v in residuals) / len(residuals)


def _condition_diagnostics(design: Sequence[Sequence[float]], tol: float) -> Dict[str, Any]:
    g = gram(design)
    evals, _ = sym_eig_jacobi(g)
    lam_max = max(evals) if evals else 0.0
    lam_min = min(evals) if evals else 0.0
    cutoff = tol * max(1.0, lam_max)
    if lam_min <= cutoff:
        cond: Optional[float] = None
    else:
        cond = math.sqrt(lam_max / lam_min)
    return {
        "gram_eigenvalue_max": lam_max,
        "gram_eigenvalue_min": lam_min,
        "singular_value_condition_number": cond,
    }


def _analytic_bias_variance(
    design: Sequence[Sequence[float]],
    beta: Sequence[float],
    lam: float,
    sigma: float,
    tol: float,
) -> Dict[str, Any]:
    """Exact Hoerl-Kennard (1970) parameter-space and in-sample prediction-space MSE."""
    g = gram(design)
    width = len(g)
    samples = len(design)
    regularized = [row[:] for row in g]
    for index in range(width):
        regularized[index][index] += lam
    reg_inv = inverse(regularized, tol)
    if reg_inv is None:
        return {"status": "undetermined", "reason": "ill_conditioned_gram_inverse"}

    # Parameter space: S = (G + lam I)^{-1} G, Cov(beta_hat) = sigma^2 (G + lam I)^{-1} G (G + lam I)^{-1}
    smoother_param = matmul(reg_inv, g)
    param_bias_vec = [
        sum((smoother_param[row][col] - (1.0 if row == col else 0.0)) * beta[col] for col in range(width))
        for row in range(width)
    ]
    param_bias_sq = sum(v * v for v in param_bias_vec) / max(width, 1)
    cov_factor = matmul(smoother_param, reg_inv)
    param_variance = sigma * sigma * sum(cov_factor[i][i] for i in range(width)) / max(width, 1)

    # Prediction space: H = X (G + lam I)^{-1} X^T
    x_reg_inv = matmul(design, reg_inv)
    hat = [[sum(x_reg_inv[r][j] * design[c][j] for j in range(width)) for c in range(samples)] for r in range(samples)]
    y_true = matvec(design, beta)
    pred_bias_vec = [
        sum((hat[r][c] - (1.0 if r == c else 0.0)) * y_true[c] for c in range(samples))
        for r in range(samples)
    ]
    pred_bias_sq = sum(v * v for v in pred_bias_vec) / max(samples, 1)
    pred_variance = sigma * sigma * sum(hat[r][c] ** 2 for r in range(samples) for c in range(samples)) / max(samples, 1)
    irreducible = sigma * sigma

    return {
        "status": "ready",
        "reference": "analytic_sampling_expectation",
        "sampling_unit": "independent Gaussian response noise conditional on fixed X",
        "bias_vector": param_bias_vec,
        "bias_squared": param_bias_sq,
        "variance": param_variance,
        "parameter_expected_mse": param_bias_sq + param_variance,
        "prediction_bias_squared": pred_bias_sq,
        "prediction_variance": pred_variance,
        "irreducible_noise": irreducible,
        "expected_prediction_error": pred_bias_sq + pred_variance + irreducible,
    }


def empirical_sampling_risk(
    design: Sequence[Sequence[float]],
    beta: Sequence[float],
    *,
    ridge_lambda: float,
    noise_sigma: float,
    repeats: int = DEFAULT_REPEATS,
    seed: int = 0,
    tol: float = DEFAULT_TOL,
) -> Dict[str, Any]:
    """Independent Monte-Carlo response-noise sampling verification for analytic risk."""
    matrix = validate_matrix(design, "X")
    coefficients = validate_vector(beta, len(matrix[0]), "beta")
    sigma = finite(noise_sigma, "noise_sigma")
    lam = finite(ridge_lambda, "ridge_lambda")
    if sigma < 0.0 or lam < 0.0 or repeats < 2:
        raise ValueError("noise_sigma >= 0, ridge_lambda >= 0, repeats >= 2 required")
    y_clean = matvec(matrix, coefficients)
    rng = random.Random(seed)
    weight_draws: List[List[float]] = []
    for _ in range(repeats):
        y_draw = [v + (rng.gauss(0.0, sigma) if sigma > 0.0 else 0.0) for v in y_clean]
        w = _weights(matrix, y_draw, lam, tol)
        if w is None:
            return {"status": "undetermined", "reason": "rank_deficient_ols" if lam == 0.0 else "ill_conditioned_ridge"}
        weight_draws.append(w)
    width = len(coefficients)
    mean_w = [sum(w[j] for w in weight_draws) / repeats for j in range(width)]
    param_bias_sq = sum((mean_w[j] - coefficients[j]) ** 2 for j in range(width)) / width
    param_var = sum(sum((w[j] - mean_w[j]) ** 2 for w in weight_draws) / repeats for j in range(width)) / width
    return {
        "status": "ready",
        "repeats": repeats,
        "parameter_bias_squared": param_bias_sq,
        "parameter_variance": param_var,
        "parameter_expected_mse": param_bias_sq + param_var,
    }


def assess_ridge_sampling(
    design: Sequence[Sequence[float]],
    beta: Sequence[float],
    *,
    ridge_lambda: float,
    noise_sigma: float,
    tol: float = DEFAULT_TOL,
) -> Dict[str, Any]:
    matrix = validate_matrix(design, "X")
    coefficients = validate_vector(beta, len(matrix[0]), "beta")
    sigma = finite(noise_sigma, "noise_sigma")
    lam = finite(ridge_lambda, "ridge_lambda")
    if sigma < 0.0 or lam < 0.0:
        raise ValueError("noise_sigma and ridge_lambda must be nonnegative")
    return _analytic_bias_variance(matrix, coefficients, lam, sigma, tol)


def ridge_family(request: Mapping[str, Any]) -> Dict[str, Any]:
    if not isinstance(request, Mapping):
        raise ValueError("ridge request must be an object")
    design_raw = request.get("X", request.get("design"))
    labels_raw = request.get("y", request.get("labels"))
    if design_raw is None or labels_raw is None:
        raise ValueError("ridge request must supply X and y")
    design = validate_matrix(design_raw, "X")
    labels = validate_vector(labels_raw, len(design), "y")
    samples = len(design)
    features = len(design[0])
    lambdas = _lambdas(request.get("ridge_lambdas", request.get("lambdas")))

    noise = request.get("noise")
    if noise is None:
        noise = {}
    if not isinstance(noise, Mapping):
        raise ValueError("noise must be an object")
    sigma = finite(noise.get("sigma", request.get("noise_sigma", 0.0)), "noise sigma")
    seed = int(noise.get("seed", request.get("noise_seed", 0)))
    repeats = int(noise.get("repeats", request.get("repeats", DEFAULT_REPEATS)))
    if sigma < 0.0:
        raise ValueError("noise sigma must be nonnegative")
    if repeats < 0:
        raise ValueError("noise repeats must be nonnegative")
    tol = finite(request.get("tol", DEFAULT_TOL), "tol")
    if tol <= 0.0:
        raise ValueError("tol must be positive")

    truth_beta = request.get("truth_beta")
    if truth_beta is not None:
        truth_beta = validate_vector(truth_beta, features, "truth_beta")

    g = gram(design)
    rank = matrix_rank(g, tol)
    cond_diag = _condition_diagnostics(design, tol)
    ols_weights = _weights(design, labels, 0.0, tol)
    if ols_weights is None:
        ols: Dict[str, Any] = {
            "status": "undetermined",
            "reason": "rank_deficient_ols",
            "rank": rank,
            "features": features,
            "samples": samples,
            **cond_diag,
        }
    else:
        ols = {
            "status": "ready",
            "weights": ols_weights,
            "mse": _mse(design, labels, ols_weights),
            "bias_variance": (
                _analytic_bias_variance(design, truth_beta, 0.0, sigma, tol)
                if truth_beta is not None
                else {"status": "needs_reference", "reason": "analytic_truth_required"}
            ),
        }

    ridge: List[Dict[str, Any]] = []
    for lam in lambdas:
        if lam == 0.0:
            continue
        weights = _weights(design, labels, lam, tol)
        if weights is None:
            ridge.append({
                "lambda": lam,
                "status": "undetermined",
                "reason": "ill_conditioned_ridge",
                "rank": rank,
            })
            continue
        ridge.append({
            "lambda": lam,
            "status": "ready",
            "weights": weights,
            "mse": _mse(design, labels, weights),
            "bias_variance": (
                _analytic_bias_variance(design, truth_beta, lam, sigma, tol)
                if truth_beta is not None
                else {"status": "needs_reference", "reason": "analytic_truth_required"}
            ),
        })

    ready = ols["status"] == "ready" or any(entry["status"] == "ready" for entry in ridge)
    return {
        "format": ENGINE_FORMAT,
        "status": "ready" if ready else "undetermined",
        "design": {"samples": samples, "features": features, "rank": rank, **cond_diag},
        "ols": ols,
        "ridge": ridge,
        "noise": {"sigma": sigma, "seed": seed, "repeats": repeats},
        "provenance": {
            "design_source": "request",
            "labels_source": "request",
            "operator_family": "ridge",
            "target_truth": "analytic" if truth_beta is not None else None,
            "noise_sigma": sigma,
            "repeats": repeats,
            "origin": request.get("provenance"),
        },
    }


__all__ = [
    "DEFAULT_LAMBDAS",
    "DEFAULT_REPEATS",
    "DEFAULT_TOL",
    "ENGINE_FORMAT",
    "assess_ridge_sampling",
    "empirical_sampling_risk",
    "ridge_family",
]
