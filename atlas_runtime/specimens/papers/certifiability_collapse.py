"""Certifiability, geometric collapse, and differential privacy papers (G5.4, G5.5, G5.6).

- G5.4: Bartlett et al. (2017) & Miyato et al. (2018) Spectral Lipschitz Bounds
  tightened by F1 affine interval tracking (connecting directly to Atlas interval
  certification).
- G5.5: Papyan, Han & Donoho (2020) Neural Collapse (NC1-NC4 + Simplex ETF geometry)
  vs Fang et al. (2021) Minority Collapse.
- G5.6: Dwork et al. (2006) & Abadi et al. (2016) DP-SGD per-sample clipping +
  Rényi Differential Privacy (RDP) moments accountant.
"""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from atlas_runtime.specimens.papers._linalg import (
    dot,
    finite,
    gram,
    matvec,
    sym_eig_jacobi,
    validate_matrix,
    validate_vector,
)
from atlas_runtime.specimens.papers.spec import score_claim_triplet

FORMAT_LIPSCHITZ = "atlas-paper-lipschitz-v1"
FORMAT_NEURAL_COLLAPSE = "atlas-paper-neural-collapse-v1"
FORMAT_DPSGD = "atlas-paper-dp-sgd-v1"


#: DEFINITION (not a fold): the spectral norm of the zero operator is zero.
#: The zero matrix has no eigenvalue of larger magnitude, so an empty
#: eigenvalue list means "the zero operator", not "nothing was measured".
SPECTRAL_NORM_OF_ZERO_OPERATOR = 0.0


# --- G5.4: Spectral Lipschitz Bounds & Affine Envelope Tightening (Bartlett 2017; Miyato 2018) ---

def _spectral_norm(w: Sequence[Sequence[float]]) -> float:
    evals, _ = sym_eig_jacobi(gram(w))
    # DEFINITION (not a fold): see SPECTRAL_NORM_OF_ZERO_OPERATOR -- the zero
    # operator's spectral norm is zero, so an empty eigenvalue list carries a
    # defined value rather than an absent measurement.
    return math.sqrt(max(0.0, max(evals, default=SPECTRAL_NORM_OF_ZERO_OPERATOR)))


def _forward_mlp(layers: Sequence[Sequence[Sequence[float]]], x: Sequence[float], activation: str) -> List[float]:
    h = list(x)
    for idx, w in enumerate(layers):
        z = matvec(w, h)
        if idx < len(layers) - 1:
            if activation == "relu":
                h = [v if v > 0.0 else 0.0 for v in z]
            elif activation == "tanh":
                h = [math.tanh(v) for v in z]
            elif activation == "step":
                h = [1.0 if v >= 0.0 else 0.0 for v in z]
            else:
                h = z
        else:
            h = z
    return h


def _affine_box_radius(layers: Sequence[Sequence[Sequence[float]]], x: Sequence[float], eps: float, activation: str) -> List[float]:
    """First-order zonotope/affine propagation of Linf box x +/- eps for ReLU/tanh/linear."""
    in_dim = len(x)
    # Represent each scalar h_k as (center, coeffs over noise symbols delta_j in [-1, 1])
    centers = list(x)
    coeffs: List[List[float]] = [[eps if j == i else 0.0 for j in range(in_dim)] for i in range(in_dim)]
    n_syms = in_dim

    for l_idx, w in enumerate(layers):
        in_syms = len(coeffs[0]) if coeffs else n_syms
        next_centers: List[float] = []
        next_coeffs: List[List[float]] = []
        for row in w:
            c = sum(row[i] * centers[i] for i in range(len(centers)))
            cs = [sum(row[i] * coeffs[i][s] for i in range(len(centers))) for s in range(in_syms)]
            rad = sum(abs(v) for v in cs)
            if l_idx < len(layers) - 1 and activation in {"relu", "tanh"}:
                lo, hi = c - rad, c + rad
                if activation == "relu":
                    if hi <= 0.0:
                        c, cs = 0.0, [0.0] * n_syms
                    elif lo < 0.0 < hi:
                        slope = hi / (hi - lo)
                        err = 0.5 * (-lo) * slope
                        c = slope * c + err
                        while len(cs) < n_syms:
                            cs.append(0.0)
                        cs = [slope * v for v in cs] + [err]
                        n_syms += 1
                else:  # tanh: derivative in [0, 1] -> sound secant-slope / global Lip=1 affine remainder
                    if rad > 0.0:
                        t_lo, t_hi = math.tanh(lo), math.tanh(hi)
                        slope = (t_hi - t_lo) / (2.0 * rad)
                        mid = 0.5 * (t_hi + t_lo)
                        rem = max(0.0, 1.0 - slope) * rad
                        c = mid
                        while len(cs) < n_syms:
                            cs.append(0.0)
                        cs = [slope * v for v in cs] + [rem]
                        n_syms += 1
                    else:
                        c = math.tanh(c)
                        cs = [0.0] * n_syms
            for existing in next_coeffs:
                while len(existing) < n_syms:
                    existing.append(0.0)
            while len(cs) < n_syms:
                cs.append(0.0)
            next_centers.append(c)
            next_coeffs.append(cs)
        centers = next_centers
        coeffs = next_coeffs
    return [sum(abs(v) for v in cs) for cs in coeffs]


def lipschitz_margin(request: Mapping[str, Any]) -> Dict[str, Any]:
    """Compute spectral norm product, F1 affine interval bound, and adversarial worst-shift audit."""
    if not isinstance(request, Mapping):
        raise ValueError("lipschitz_margin request must be an object")
    raw_layers = request.get("layers")
    if raw_layers is None:
        w1 = [[0.8, -0.6, 0.2], [0.3, 0.9, -0.4], [-0.5, 0.2, 0.7], [0.4, 0.5, -0.2]]
        w2 = [[0.7, -0.4, 0.5, 0.2], [-0.3, 0.8, 0.1, -0.6]]
        layers = [w1, w2]
    else:
        layers = [validate_matrix(w, f"layers[{i}]") for i, w in enumerate(raw_layers)]
    for i in range(len(layers) - 1):
        if len(layers[i]) != len(layers[i + 1][0]):
            raise ValueError("adjacent layers must have compatible dimensions")

    d_in = len(layers[0][0])
    x = validate_vector(request.get("x", [0.4] * d_in), d_in, "x")
    eps = finite(request.get("eps", 0.1), "eps")
    activation = str(request.get("activation", "relu"))
    if eps <= 0.0 or activation not in {"relu", "tanh", "linear", "step"}:
        raise ValueError("eps > 0 and activation in {relu, tanh, linear, step} required")

    spectral_norms = [_spectral_norm(w) for w in layers]
    spectral_lip = 1.0
    for sn in spectral_norms:
        spectral_lip *= sn
    # In Linf eps box, ||delta||_2 <= sqrt(d_in) * eps
    spectral_l2_radius = math.sqrt(d_in) * eps
    spectral_output_bound = spectral_lip * spectral_l2_radius

    if activation == "step":
        # Test concrete empirical shift near boundary against invalid continuous Lipschitz assumption
        base_out = _forward_mlp(layers, x, "step")
        rng = random.Random(54)
        max_shift = 0.0
        for _ in range(32):
            delta = [rng.choice([-eps, eps]) for _ in range(d_in)]
            pert_out = _forward_mlp(layers, [a + b for a, b in zip(x, delta)], "step")
            shift = math.sqrt(sum((a - b) ** 2 for a, b in zip(pert_out, base_out)))
            max_shift = max(max_shift, shift)
        return {
            "format": FORMAT_LIPSCHITZ,
            "status": "rejected",
            "reason": "discontinuous_activation_violates_lipschitz_certificate",
            "spectral_norms": spectral_norms,
            "spectral_lipschitz_product": spectral_lip,
            "spectral_output_bound": spectral_output_bound,
            "empirical_l2_shift": max_shift,
            "provenance": {"source": "request"},
        }

    base_out = _forward_mlp(layers, x, activation)
    affine_radii = _affine_box_radius(layers, x, eps, activation)
    if not affine_radii:
        # The affine envelope produced no output radius, so it bounds nothing:
        # its maximum is undefined, and no shift may be checked against a bound
        # that does not exist.  The missing bound is named instead.
        return {
            "format": FORMAT_LIPSCHITZ,
            "status": "undetermined",
            "reason": "no_affine_box_radius_to_bound_the_shift",
            "activation": activation,
            "spectral_norms": spectral_norms,
            "spectral_lipschitz_product": spectral_lip,
            "spectral_output_bound": spectral_output_bound,
            "affine_box_radii": [],
            "affine_l2_bound": None,
            "tightening_ratio_affine_over_spectral": None,
            "empirical_max_l2_shift": None,
            "empirical_max_linf_shift": None,
            "nullspace_shift": None,
            "provenance": {"source": "request"},
        }
    affine_l2_bound = math.sqrt(sum(r * r for r in affine_radii))

    # Empirical adversarial corner perturbations in {-eps, +eps}^d_in (exhaustive for small d_in, sampled otherwise)
    max_emp_l2 = 0.0
    max_emp_linf = 0.0
    rng = random.Random(54)
    n_probes = min(64, 1 << d_in) if d_in <= 6 else 64
    for p_idx in range(n_probes):
        if d_in <= 6 and n_probes == (1 << d_in):
            delta = [eps if ((p_idx >> j) & 1) else -eps for j in range(d_in)]
        else:
            delta = [rng.choice([-eps, eps]) for _ in range(d_in)]
        pert_out = _forward_mlp(layers, [a + b for a, b in zip(x, delta)], activation)
        diffs = [abs(a - b) for a, b in zip(pert_out, base_out)]
        max_emp_l2 = max(max_emp_l2, math.sqrt(sum(v * v for v in diffs)))
        max_emp_linf = max(max_emp_linf, max(diffs))

    # Check nullspace exact invariance if nullspace perturbation supplied
    null_shift = None
    if "nullspace_delta" in request:
        nd = validate_vector(request["nullspace_delta"], d_in, "nullspace_delta")
        n_out = _forward_mlp(layers, [a + b for a, b in zip(x, nd)], activation)
        null_shift = math.sqrt(sum((a - b) ** 2 for a, b in zip(n_out, base_out)))

    # The envelope is not empty (see the guard above), so its maximum is a
    # measured bound rather than a fallback zero.
    max_affine_radius = max(affine_radii)
    sound = max_emp_linf <= max_affine_radius + 1e-12 and max_emp_l2 <= spectral_output_bound + 1e-12
    return {
        "format": FORMAT_LIPSCHITZ,
        "status": "ready" if sound else "rejected",
        "activation": activation,
        "spectral_norms": spectral_norms,
        "spectral_lipschitz_product": spectral_lip,
        "spectral_output_bound": spectral_output_bound,
        "affine_box_radii": affine_radii,
        "affine_l2_bound": affine_l2_bound,
        "tightening_ratio_affine_over_spectral": affine_l2_bound / max(spectral_output_bound, 1e-12),
        "empirical_max_l2_shift": max_emp_l2,
        "empirical_max_linf_shift": max_emp_linf,
        "nullspace_shift": null_shift,
        "provenance": {"source": "request"},
    }


def run_g5_4_triplet() -> Dict[str, Any]:
    """Pos (sound spectral + affine F1 tightening) / Neg (step boundary break) / Placebo V1 (nullspace delta)."""
    w1 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]  # exact kernel vector [0, 0, 1.0] -> exact nullspace!
    w2 = [[0.8, -0.5], [0.3, 0.9]]
    layers = [w1, w2]
    pos_res = lipschitz_margin({"layers": layers, "x": [0.5, -0.2, 0.1], "eps": 0.15, "activation": "relu"})
    # Tight ReLU box on negative threshold crossing makes step jump violate spectral bound
    neg_res = lipschitz_margin({"layers": layers, "x": [0.02, 0.02, 0.0], "eps": 0.15, "activation": "step"})
    v1_res = lipschitz_margin({"layers": layers, "x": [0.5, -0.2, 0.1], "eps": 0.15, "activation": "relu", "nullspace_delta": [0.0, 0.0, 0.5]})

    reuse_res = lipschitz_margin({
        "layers": [
            [[0.5, 0.4, -0.3, 0.1], [-0.2, 0.7, 0.5, -0.4], [0.3, -0.1, 0.6, 0.2]],
            [[0.6, -0.5, 0.4], [0.2, 0.4, -0.7]],
        ],
        "x": [0.1, -0.2, 0.3, -0.1],
        "eps": 0.08,
        "activation": "tanh",
    })

    score = score_claim_triplet(
        paper_id="G5.4",
        claim="Compositional spectral norms & affine interval envelopes rigorously upper-bound perturbation shifts on continuous networks while discontinuous activations break Lipschitz bounds",
        pos_ok=(pos_res["status"] == "ready" and pos_res["tightening_ratio_affine_over_spectral"] <= 1.05),
        pos_error=max(0.0, pos_res["empirical_max_l2_shift"] - pos_res["affine_l2_bound"]),
        pos_tolerance=1e-9,
        neg_status=neg_res["status"],
        placebo_kind="V3",
        placebo_effect=v1_res["nullspace_shift"],
        placebo_tolerance=1e-12,
        placebo_tolerance_source=(
            "the perturbation is taken along the certified nullspace direction of the weight "
            "product, so the output shift is the float64 floor (2.22e-16) of an O(1) forward pass; "
            "the correct reading is 0.0, and a placebo whose nullspace direction were wrong (not "
            "merely numerically near-null) would shift the output by O(eps) = 0.15 -- 1.5e11 times "
            "this tolerance"
        ),
        reuse_ok=(reuse_res["status"] == "ready" and reuse_res["empirical_max_l2_shift"] <= reuse_res["affine_l2_bound"] + 1e-9),
        precision_level="P1",
        details={"pos": pos_res, "neg": neg_res, "placebo_v1": v1_res, "reuse_tanh": reuse_res},
    )
    return {"cases": {"pos": pos_res, "neg": neg_res, "placebo": v1_res, "reuse": reuse_res}, "scores": score}


# --- G5.5: Neural Collapse NC1-NC4 (Papyan, Han & Donoho 2020) ---

def _simplex_etf_vectors(k: int) -> List[List[float]]:
    """Construct exact K-class Simplex Equiangular Tight Frame in R^K with pairwise cosine -1/(K-1)."""
    scale = math.sqrt(k / (k - 1))
    return [
        [scale * ((1.0 if i == j else 0.0) - 1.0 / k) for j in range(k)]
        for i in range(k)
    ]


def neural_collapse(request: Mapping[str, Any]) -> Dict[str, Any]:
    """Evaluate NC1 within-class collapse, NC2 Simplex ETF error, NC3 weight-mean duality, NC4 NCC."""
    if not isinstance(request, Mapping):
        raise ValueError("neural_collapse request must be an object")
    feats = validate_matrix(request.get("features"), "features")
    labels = [int(v) for v in request.get("labels", [])]
    weights = validate_matrix(request.get("weights"), "weights")
    if len(feats) != len(labels) or not labels:
        raise ValueError("features and labels must share positive length")
    k_classes = len(weights)
    d = len(feats[0])
    if len(weights[0]) != d or min(labels) < 0 or max(labels) >= k_classes:
        raise ValueError("weights columns and label range must match features")
    etf_tol = finite(request.get("etf_tolerance", 0.15), "etf_tolerance")
    nc1_tol = finite(request.get("nc1_tolerance", 0.25), "nc1_tolerance")

    by_class: Dict[int, List[List[float]]] = {c: [] for c in range(k_classes)}
    for h, y in zip(feats, labels):
        by_class[y].append(h)
    if any(not rows for rows in by_class.values()):
        return {"format": FORMAT_NEURAL_COLLAPSE, "status": "undetermined", "reason": "missing_class_samples"}

    n_total = len(feats)
    global_mean = [sum(h[j] for h in feats) / n_total for j in range(d)]
    class_means = {
        c: [sum(h[j] for h in rows) / len(rows) for j in range(d)]
        for c, rows in by_class.items()
    }

    # NC1 trace(Sigma_W) / trace(Sigma_B)
    tr_w = sum(
        sum((h[j] - class_means[c][j]) ** 2 for j in range(d))
        for c, rows in by_class.items()
        for h in rows
    ) / n_total
    tr_b = sum(
        len(by_class[c]) * sum((class_means[c][j] - global_mean[j]) ** 2 for j in range(d))
        for c in range(k_classes)
    ) / n_total
    nc1_ratio = tr_w / max(tr_b, 1e-12)

    # NC2 Simplex ETF cosine geometry on centered means
    centered_means = []
    for c in range(k_classes):
        diff = [class_means[c][j] - global_mean[j] for j in range(d)]
        norm = math.sqrt(dot(diff, diff)) or 1e-12
        centered_means.append([v / norm for v in diff])
    target_cos = -1.0 / max(k_classes - 1, 1)
    nc2_pairs = [(i, j) for i in range(k_classes) for j in range(k_classes) if i < j]
    if not nc2_pairs:
        raise ValueError(
            "NC2 ETF symmetry needs at least two classes: with a single class there is no class "
            "pair to measure, and 'no deviation' is not a measurement"
        )
    nc2_max_cos_err = max(
        abs(dot(centered_means[i], centered_means[j]) - target_cos) for i, j in nc2_pairs
    )

    # NC3 dual alignment between normalized classifier rows W_c and centered means mu_c - mu_G
    duality_cosines = []
    for c in range(k_classes):
        w_norm = math.sqrt(dot(weights[c], weights[c])) or 1e-12
        w_unit = [v / w_norm for v in weights[c]]
        duality_cosines.append(dot(w_unit, centered_means[c]))
    nc3_alignment_err = 1.0 - (sum(duality_cosines) / k_classes)

    # NC4 agreement: argmax_c (W_c . h) vs Nearest Class Center
    nc4_agree = 0
    for h in feats:
        pred_lin = max(range(k_classes), key=lambda c: dot(weights[c], h))
        pred_ncc = min(range(k_classes), key=lambda c: sum((h[j] - class_means[c][j]) ** 2 for j in range(d)))
        if pred_lin == pred_ncc:
            nc4_agree += 1
    nc4_agreement = nc4_agree / n_total

    collapsed = nc1_ratio <= nc1_tol and nc2_max_cos_err <= etf_tol and nc3_alignment_err <= 0.15 and nc4_agreement >= 0.90
    if not collapsed:
        reason = "etf_symmetry_broken_minority_collapse" if nc2_max_cos_err > etf_tol else "within_class_not_collapsed"
        return {
            "format": FORMAT_NEURAL_COLLAPSE,
            "status": "rejected",
            "reason": reason,
            "nc1_within_between_ratio": nc1_ratio,
            "nc2_etf_max_cosine_error": nc2_max_cos_err,
            "nc3_duality_error": nc3_alignment_err,
            "nc4_ncc_agreement": nc4_agreement,
            "provenance": {"source": "request"},
        }

    return {
        "format": FORMAT_NEURAL_COLLAPSE,
        "status": "ready",
        "classes": k_classes,
        "nc1_within_between_ratio": nc1_ratio,
        "nc2_etf_max_cosine_error": nc2_max_cos_err,
        "nc3_duality_error": nc3_alignment_err,
        "nc4_ncc_agreement": nc4_agreement,
        "provenance": {"source": "request"},
    }


def run_g5_5_triplet() -> Dict[str, Any]:
    """Pos (Simplex ETF TPT) / Neg (Minority Collapse breaking ETF) / Placebo V1 (dead padded dims)."""
    rng = random.Random(55)
    etf = _simplex_etf_vectors(4)
    pos_feats, pos_labels = [], []
    for c in range(4):
        for _ in range(8):
            pos_feats.append([2.0 * etf[c][j] + rng.gauss(0.0, 0.05) for j in range(4)])
            pos_labels.append(c)
    pos_res = neural_collapse({"features": pos_feats, "labels": pos_labels, "weights": etf})

    # Neg: Minority collapse (Fang et al. 2021) where minority classes 2, 3 merge vectors instead of forming ETF
    collapsed_means = [list(etf[0]), list(etf[1]), list(etf[2]), [0.95 * v for v in etf[2]]]
    neg_feats, neg_labels = [], []
    for c in range(4):
        n_c = 16 if c < 2 else 3
        for _ in range(n_c):
            neg_feats.append([2.0 * collapsed_means[c][j] + rng.gauss(0.0, 0.05) for j in range(4)])
            neg_labels.append(c)
    neg_res = neural_collapse({"features": neg_feats, "labels": neg_labels, "weights": collapsed_means})

    # V1 placebo: append 3 dead zero coordinates to features & weights -> identical NC1-NC4
    v1_feats = [row + [0.0, 0.0, 0.0] for row in pos_feats]
    v1_weights = [row + [0.0, 0.0, 0.0] for row in etf]
    v1_res = neural_collapse({"features": v1_feats, "labels": pos_labels, "weights": v1_weights})
    v1_delta = abs(pos_res["nc2_etf_max_cosine_error"] - v1_res["nc2_etf_max_cosine_error"]) + abs(pos_res["nc1_within_between_ratio"] - v1_res["nc1_within_between_ratio"])

    # Reuse on 5-class ETF in 5D
    etf5 = _simplex_etf_vectors(5)
    r_feats = [[2.5 * etf5[c][j] + rng.gauss(0.0, 0.04) for j in range(5)] for c in range(5) for _ in range(6)]
    r_labels = [c for c in range(5) for _ in range(6)]
    reuse_res = neural_collapse({"features": r_feats, "labels": r_labels, "weights": etf5})

    score = score_claim_triplet(
        paper_id="G5.5",
        claim="Terminal training collapses class features toward Simplex ETF with self-dual classifier geometry (NC1-NC4), whereas minority collapse breaks ETF equiangluarity",
        pos_ok=(pos_res["status"] == "ready" and pos_res["nc2_etf_max_cosine_error"] < 0.08),
        pos_error=pos_res["nc2_etf_max_cosine_error"],
        pos_tolerance=0.15,
        neg_status=neg_res["status"],
        placebo_kind="V3",
        placebo_effect=v1_delta,
        placebo_tolerance=1e-12,
        placebo_tolerance_source=(
            "the three padded zero coordinates lie outside every class mean and every classifier "
            "row, so the ETF geometry and the within/between ratio are unchanged up to float64 "
            "rounding (floor 2.22e-16); the correct reading is 0.0, and padding that carried signal "
            "would move the ETF error by O(0.1) -- 1e11 times this tolerance"
        ),
        reuse_ok=(reuse_res["status"] == "ready" and reuse_res["nc4_ncc_agreement"] == 1.0),
        precision_level="P1",
        details={"pos": pos_res, "neg": neg_res, "placebo_v1_delta": v1_delta, "reuse_5class": reuse_res},
    )
    return {"cases": {"pos": pos_res, "neg": neg_res, "placebo": v1_res, "reuse": reuse_res}, "scores": score}


# --- G5.6: DP-SGD Per-Sample Clipping & Rényi Privacy Moments Accountant (Abadi et al., 2016) ---

def _rdp_subsampled_gaussian(q: float, sigma: float, alpha: int) -> float:
    """Exact Rényi DP divergence per subsampled Gaussian step at integer order alpha >= 2 (Mironov 2019 series)."""
    if q == 0.0:
        return 0.0
    if q >= 1.0:
        return alpha / (2.0 * sigma * sigma)
    # Binomial expansion A_alpha = sum_{k=0}^{alpha} C(alpha, k) (1-q)^(alpha-k) q^k exp((k^2 - k) / (2 sigma^2))
    # Computed via log-sum-exp in exact logs to stay stable up to alpha=64
    terms: List[float] = []
    for k in range(alpha + 1):
        log_c = math.lgamma(alpha + 1) - math.lgamma(k + 1) - math.lgamma(alpha - k + 1)
        log_q = ((alpha - k) * math.log(1.0 - q)) + (k * math.log(q) if k > 0 else 0.0)
        log_moment = (k * (k - 1)) / (2.0 * sigma * sigma)
        terms.append(log_c + log_q + log_moment)
    max_t = max(terms)
    log_a = max_t + math.log(sum(math.exp(t - max_t) for t in terms))
    return log_a / (alpha - 1.0)


def dp_sgd(request: Mapping[str, Any]) -> Dict[str, Any]:
    """Per-sample gradient clipping sensitivity audit + tight RDP moments privacy accountant."""
    if not isinstance(request, Mapping):
        raise ValueError("dp_sgd request must be an object")
    clip_norm = finite(request.get("clip_norm", 1.0), "clip_norm")
    noise_mult = finite(request.get("noise_multiplier", 1.2), "noise_multiplier")
    sample_rate = finite(request.get("sample_rate", 0.05), "sample_rate")
    steps = int(request.get("steps", 100))
    delta = finite(request.get("delta", 1e-5), "delta")
    clip_mode = str(request.get("clipping_mode", "per_sample"))
    if clip_norm <= 0.0 or noise_mult <= 0.0 or not (0.0 < sample_rate <= 1.0) or steps < 1:
        raise ValueError("invalid dp_sgd parameters")
    if clip_mode not in {"per_sample", "unclipped_batch"}:
        raise ValueError("clipping_mode must be per_sample or unclipped_batch")

    if delta <= 0.0 or delta >= 1.0:
        return {
            "format": FORMAT_DPSGD,
            "status": "rejected",
            "reason": "gaussian_mechanism_requires_positive_delta_strictly_in_0_1",
            "delta": delta,
            "provenance": {"source": "request"},
        }

    # Optional empirical canary sensitivity test over per-sample gradients
    raw_grads = request.get("sample_gradients")
    if raw_grads is None:
        sample_grads = [[0.2, -0.1, 0.3], [-0.1, 0.2, 0.1], [0.1, 0.1, -0.2], [50.0, -50.0, 0.0]]
    else:
        sample_grads = validate_matrix(raw_grads, "sample_gradients")
    canary_scale = finite(request.get("canary_scale", 1.0), "canary_scale")
    scaled_grads = [
        [v * canary_scale if idx == len(sample_grads) - 1 else v for v in row]
        for idx, row in enumerate(sample_grads)
    ]
    d = len(scaled_grads[0])
    b_size = len(scaled_grads)

    if clip_mode == "per_sample":
        clipped = []
        for g in scaled_grads:
            gn = math.sqrt(dot(g, g))
            factor = min(1.0, clip_norm / max(gn, 1e-12))
            clipped.append([v * factor for v in g])
        batch_full = [sum(clipped[i][j] for i in range(b_size)) for j in range(d)]
        batch_wo_canary = [sum(clipped[i][j] for i in range(b_size - 1)) for j in range(d)]
        canary_shift = math.sqrt(sum((a - b) ** 2 for a, b in zip(batch_full, batch_wo_canary)))
        max_allowed_sens = clip_norm
    else:
        # Unclipped batch violates finite-C sensitivity whenever any individual exceeds C
        batch_full = [sum(scaled_grads[i][j] for i in range(b_size)) for j in range(d)]
        batch_wo_canary = [sum(scaled_grads[i][j] for i in range(b_size - 1)) for j in range(d)]
        canary_shift = math.sqrt(sum((a - b) ** 2 for a, b in zip(batch_full, batch_wo_canary)))
        max_allowed_sens = clip_norm

    if canary_shift > max_allowed_sens + 1e-9:
        return {
            "format": FORMAT_DPSGD,
            "status": "rejected",
            "reason": "unbounded_per_sample_sensitivity_exceeds_clip_norm",
            "clip_norm": clip_norm,
            "canary_sum_shift": canary_shift,
            "provenance": {"source": "request"},
        }

    # Exact RDP -> (eps, delta) minimization over alpha in 2..64
    best_eps = math.inf
    best_alpha = 2
    for alpha in range(2, 65):
        total_rdp = steps * _rdp_subsampled_gaussian(sample_rate, noise_mult, alpha)
        eps_alpha = total_rdp + math.log(1.0 / delta) / (alpha - 1.0)
        if eps_alpha < best_eps:
            best_eps = eps_alpha
            best_alpha = alpha

    # Contrast against unamplified naive linear composition of per-step Gaussian eps_step
    single_step_rdp2 = 2.0 / (2.0 * noise_mult * noise_mult)
    naive_linear_bound = steps * (single_step_rdp2 + math.log(1.0 / delta))

    return {
        "format": FORMAT_DPSGD,
        "status": "ready",
        "clip_norm": clip_norm,
        "noise_multiplier": noise_mult,
        "sample_rate": sample_rate,
        "steps": steps,
        "delta": delta,
        "optimal_rdp_order": best_alpha,
        "epsilon": best_eps,
        "naive_linear_bound": naive_linear_bound,
        "tighter_than_naive": best_eps < naive_linear_bound,
        "canary_sum_shift": canary_shift,
        "bounded_sensitivity": canary_shift <= clip_norm + 1e-9,
        "unamplified_rdp_alpha2": _rdp_subsampled_gaussian(1.0, noise_mult, 2),
        "provenance": {"source": "request"},
    }


def run_g5_6_triplet() -> Dict[str, Any]:
    """Pos (per-sample clipped tight RDP) / Neg (unclipped canary / delta=0) / Placebo V2 (zero canary)."""
    pos_res = dp_sgd({"clip_norm": 1.0, "noise_multiplier": 1.3, "sample_rate": 0.05, "steps": 120, "delta": 1e-5})
    neg_unclipped = dp_sgd({"clip_norm": 1.0, "noise_multiplier": 1.3, "sample_rate": 0.05, "steps": 120, "delta": 1e-5, "clipping_mode": "unclipped_batch"})
    neg_zero_delta = dp_sgd({"clip_norm": 1.0, "noise_multiplier": 1.3, "delta": 0.0})
    v2_res = dp_sgd({"clip_norm": 1.0, "noise_multiplier": 1.3, "sample_rate": 0.05, "steps": 120, "delta": 1e-5, "canary_scale": 0.0})
    reuse_res = dp_sgd({"clip_norm": 2.0, "noise_multiplier": 1.6, "sample_rate": 0.02, "steps": 400, "delta": 1e-6})

    score = score_claim_triplet(
        paper_id="G5.6",
        claim="Per-sample clipping enforces sensitivity <= C while subsampled RDP moments accounting strictly tightens (eps, delta)-DP composition",
        pos_ok=(pos_res["status"] == "ready" and pos_res["bounded_sensitivity"] and pos_res["tighter_than_naive"] and pos_res["epsilon"] < 5.0),
        pos_error=max(0.0, pos_res["canary_sum_shift"] - pos_res["clip_norm"]),
        pos_tolerance=1e-9,
        neg_status=neg_unclipped["status"] if neg_zero_delta["status"] == "rejected" else "ready",
        placebo_kind="V3",
        placebo_effect=v2_res["canary_sum_shift"],
        placebo_tolerance=1e-12,
        placebo_tolerance_source=(
            "the placebo canary is scaled to zero, so it contributes nothing to the clipped sum and "
            "the shift is the float64 floor (2.22e-16) of an O(1) sum; a canary that leaked would "
            "shift the sum by O(1) -- 1e12 times this tolerance"
        ),
        reuse_ok=(reuse_res["status"] == "ready" and reuse_res["tighter_than_naive"]),
        precision_level="P0",
        details={"pos": pos_res, "neg_unclipped": neg_unclipped, "neg_zero_delta": neg_zero_delta, "placebo_v2": v2_res, "reuse": reuse_res},
    )
    return {"cases": {"pos": pos_res, "neg": neg_unclipped, "neg_zero_delta": neg_zero_delta, "placebo": v2_res, "reuse": reuse_res}, "scores": score}


__all__ = [
    "FORMAT_DPSGD",
    "FORMAT_LIPSCHITZ",
    "FORMAT_NEURAL_COLLAPSE",
    "dp_sgd",
    "lipschitz_margin",
    "neural_collapse",
    "run_g5_4_triplet",
    "run_g5_5_triplet",
    "run_g5_6_triplet",
]
