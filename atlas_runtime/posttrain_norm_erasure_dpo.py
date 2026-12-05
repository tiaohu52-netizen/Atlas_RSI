"""DPO 对齐：偏好学习与隐式奖励的对照。"""

from __future__ import annotations
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from atlas_runtime.specimens.papers._linalg import dot, finite, gram, matmul, matvec, solve_linear, sym_eig_jacobi, transpose, validate_matrix, validate_vector
from atlas_runtime.specimens.papers.spec import score_claim_triplet
from .posttrain_norm_erasure_formats import FORMAT_DPO

def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)

def dpo_alignment(request: Mapping[str, Any]) -> Dict[str, Any]:
    """Optimize exact DPO Bradley-Terry objective and verify implicit reward margin & reference anchor."""
    if not isinstance(request, Mapping):
        raise ValueError("dpo_alignment request must be an object")
    phi_w = validate_matrix(request.get("phi_w", [[1.2, 0.3, -0.2], [0.9, 0.6, 0.1], [1.4, -0.1, 0.3], [0.8, 0.7, -0.4]]), "phi_w")
    phi_l = validate_matrix(request.get("phi_l", [[-0.5, 0.2, 0.6], [-0.4, -0.3, 0.5], [-0.2, 0.5, 0.4], [-0.6, -0.1, 0.7]]), "phi_l")
    if len(phi_w) != len(phi_l) or len(phi_w[0]) != len(phi_l[0]):
        raise ValueError("phi_w and phi_l must share shape (n_pairs, dim)")
    dim = len(phi_w[0])
    theta_ref = validate_vector(request.get("theta_ref", [0.0] * dim), dim, "theta_ref")
    theta = validate_vector(request.get("theta0", theta_ref), dim, "theta0")
    beta = finite(request.get("beta", 0.4), "beta")
    use_reference = bool(request.get("use_reference", True))
    steps = int(request.get("steps", 60))
    lr = finite(request.get("lr", 0.35), "lr")
    if steps <= 0 or lr <= 0.0:
        raise ValueError("steps and lr must be positive")

    if beta <= 0.0 or not use_reference:
        return {
            "format": FORMAT_DPO,
            "status": "rejected",
            "reason": "invalid_dpo_temperature_or_missing_reference",
            "beta": beta,
            "use_reference": use_reference,
            "provenance": {"source": "request"},
        }

    n_pairs = len(phi_w)
    deltas = [[phi_w[i][j] - phi_l[i][j] for j in range(dim)] for i in range(n_pairs)]
    for _ in range(steps):
        grad = [0.0] * dim
        for delta in deltas:
            diff = [theta[j] - theta_ref[j] for j in range(dim)]
            margin = beta * dot(diff, delta)
            coeff = -beta * (1.0 - _sigmoid(margin)) / n_pairs
            for j in range(dim):
                grad[j] += coeff * delta[j]
        theta = [theta[j] - lr * grad[j] for j in range(dim)]

    diff_final = [theta[j] - theta_ref[j] for j in range(dim)]
    margins = [beta * dot(diff_final, delta) for delta in deltas]
    probs = [_sigmoid(m) for m in margins]
    dpo_loss = -sum(math.log(max(p, 1e-15)) for p in probs) / n_pairs
    pref_acc = sum(1 for m in margins if m > 0.0) / n_pairs
    kl_anchor_norm = math.sqrt(sum(v * v for v in diff_final))
    mean_margin = sum(margins) / n_pairs
    mean_bt_prob = sum(probs) / n_pairs

    return {
        "format": FORMAT_DPO,
        "status": "ready",
        "beta": beta,
        "dpo_loss": dpo_loss,
        "preference_accuracy": pref_acc,
        "mean_implicit_reward_margin": mean_margin,
        "mean_bradley_terry_prob": mean_bt_prob,
        "kl_anchor_l2_shift": kl_anchor_norm,
        "theta": theta,
        "provenance": {"source": "request"},
    }

def run_g6_4_triplet() -> Dict[str, Any]:
    """Pos (DPO recovers Bradley-Terry reward margin) / Neg (beta<=0 or no ref) / V2 (tied pairs)."""
    pos_res = dpo_alignment({"beta": 0.4, "steps": 80, "lr": 0.4})
    neg_res = dpo_alignment({"beta": -0.2})
    neg_no_ref = dpo_alignment({"beta": 0.4, "use_reference": False})

    # V2 placebo: symmetric tied preferences phi_w == phi_l -> exact zero margin and shift
    tied = [[1.0, -0.5, 0.25], [0.2, 0.8, -0.4]]
    v2_res = dpo_alignment({"phi_w": tied, "phi_l": tied, "beta": 0.4, "steps": 40})

    # Cross-task reuse: 5D preference dataset with beta=0.25
    reuse_w = [[1.0, 0.5, -0.2, 0.4, 0.1], [0.7, 0.9, 0.2, -0.1, 0.3], [1.3, 0.1, 0.6, 0.2, -0.2]]
    reuse_l = [[-0.4, -0.2, 0.5, -0.3, 0.2], [-0.5, 0.1, -0.4, 0.5, -0.2], [-0.2, -0.6, -0.1, -0.4, 0.3]]
    reuse_res = dpo_alignment({"phi_w": reuse_w, "phi_l": reuse_l, "beta": 0.25, "steps": 90, "lr": 0.5})

    pos_ok = (
        pos_res["status"] == "ready"
        and pos_res["preference_accuracy"] == 1.0
        and pos_res["mean_bradley_terry_prob"] >= 0.9
    )
    reuse_ok = (
        reuse_res["status"] == "ready"
        and reuse_res["preference_accuracy"] == 1.0
        and reuse_res["mean_bradley_terry_prob"] >= 0.85
    )

    score = score_claim_triplet(
        paper_id="G6.4",
        claim="DPO reparameterizes the KL-constrained reward in closed form and recovers chosen-over-rejected Bradley-Terry preference margins without a separate reward model",
        pos_ok=pos_ok,
        pos_error=max(0.0, 1.0 - pos_res["mean_bradley_terry_prob"]),
        pos_tolerance=0.1,
        neg_status=neg_res["status"],
        neg_rejected=(neg_res["status"] == "rejected" and neg_no_ref["status"] == "rejected"),
        placebo_kind="V3",
        placebo_effect=max(abs(v2_res["mean_implicit_reward_margin"]), v2_res["kl_anchor_l2_shift"]),
        placebo_tolerance=1e-12,
        placebo_tolerance_source=(
            "the placebo pair is tied, so the implicit reward margin and the KL anchor shift are "
            "both analytically zero; the correct reading is 0.0 and the float64 floor of an O(1) "
            "logit difference is 2.22e-16, while a pair that was not tied would show O(1) -- 1e12 "
            "times this tolerance"
        ),
        reuse_ok=reuse_ok,
        precision_level="P1",
        details={"pos": pos_res, "neg": neg_res, "neg_no_ref": neg_no_ref, "placebo_v2": v2_res, "reuse": reuse_res},
    )
    return {"cases": {"pos": pos_res, "neg": neg_res, "neg_no_ref": neg_no_ref, "placebo": v2_res, "reuse": reuse_res}, "scores": score}
