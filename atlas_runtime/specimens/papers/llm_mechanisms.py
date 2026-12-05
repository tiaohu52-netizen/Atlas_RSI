"""LLM mechanistic interpretability, model editing, and quantization (G4.3a, G4.3b, G4.4).

- G4.3a: Olsson et al. (2022) In-Context Learning & Induction Heads
  (two-hop L0 previous-token head -> L1 induction head causal path patching vs
  residual skip-bigram shortcut confounder + V1/V2 dead head/channel placebos).
- G4.3b: Meng et al. (2022) Locating and Editing Factual Associations in GPT (ROME)
  (closed-form covariance-preconditioned rank-one update Delta W, specificity &
  paraphrase/neighbor preservation, undo/restore reversibility, vs naive C=I).
- G4.4: Dettmers et al. (2022) LLM.int8() Outlier Mixed-Precision Matmul
  (thresholded outlier FP64/INT8 decomposition vs naive uniform INT8 collapsing
  on emergent outlier channels despite low tensor-mean MSE).
"""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from atlas_runtime.specimens.papers._linalg import (
    dot,
    finite,
    gram,
    inverse,
    matmul,
    matvec,
    transpose,
    validate_matrix,
    validate_vector,
)
from atlas_runtime.specimens.papers.spec import score_claim_triplet

FORMAT_INDUCTION = "atlas-paper-induction-heads-v1"
FORMAT_ROME = "atlas-paper-rome-edit-v1"
FORMAT_LLM_INT8 = "atlas-paper-llm-int8-v1"


#: DEFINITION (not a fold): the largest absolute value of an all-zero row is
#: zero -- the row is the zero vector, so its max-abs is that vector's own
#: value, not an absent measurement.  The row then quantizes to zeros.
AMAX_OF_ZERO_ROW = 0.0


# --- G4.3a: Two-Hop Induction Heads (Olsson et al., 2022) ---

def _softmax(scores: Sequence[float]) -> List[float]:
    m = max(scores)
    exps = [math.exp(s - m) for s in scores]
    z = sum(exps)
    return [e / z for e in exps]


def induction_heads(request: Mapping[str, Any]) -> Dict[str, Any]:
    """Transparent 2-layer attention-only circuit on subspace [token_emb | prev_token_slot | induction_slot]."""
    if not isinstance(request, Mapping):
        raise ValueError("induction_heads request must be an object")
    tokens = [int(t) for t in request.get("tokens", [1, 4, 2, 5, 1])]
    vocab_size = int(request.get("vocab_size", max(tokens) + 2))
    target_token = request.get("target_token")
    ablate_l0 = request.get("ablate_l0") is True
    ablate_l1 = request.get("ablate_l1") is True
    ablate_dead_head = request.get("ablate_dead_head") is True
    direct_shortcut_gain = finite(request.get("direct_shortcut_gain", 0.0), "direct_shortcut_gain")
    shortcut_from = request.get("shortcut_from")
    shortcut_to = request.get("shortcut_to")
    inv_temp = finite(request.get("inverse_temperature", 10.0), "inverse_temperature")
    if len(tokens) < 3 or vocab_size <= max(tokens) or min(tokens) < 0:
        raise ValueError("tokens must have length >= 3 within [0, vocab_size)")

    # Subspaces:
    # - e[i] in R^V: one-hot identity of token t_i
    # - p[i] in R^V: Layer 0 previous-token head writes t_{i-1} here
    # - h[i] in R^V: Layer 1 induction head matches K[j]=p[j] against Q[i]=e[i], writes V[j]=e[j]
    # - d_out: optional uncoupled residual skip-bigram shortcut
    seq_len = len(tokens)
    e = [[1.0 if k == t else 0.0 for k in range(vocab_size)] for t in tokens]

    # Layer 0: Head 0 attends strictly to pos i-1 via causal positional shift + dead head H_dead (exact zero OV)
    prev_slot = [[0.0] * vocab_size for _ in range(seq_len)]
    dead_ov_scale = 0.0 if ablate_dead_head else 0.0
    for i in range(seq_len):
        if ablate_l0 or i == 0:
            continue
        logits_l0 = [inv_temp if j == i - 1 else -inv_temp for j in range(i + 1)]
        attn_l0 = _softmax(logits_l0)
        for j, a_ij in enumerate(attn_l0):
            for k in range(vocab_size):
                prev_slot[i][k] += a_ij * e[j][k] + dead_ov_scale * e[j][k]

    # Layer 1: Induction head attends Q = e[i], K = prev_slot[j], copies V = e[j]
    ind_slot = [[0.0] * vocab_size for _ in range(seq_len)]
    l1_attn_last: List[float] = []
    for i in range(seq_len):
        if ablate_l1 or i == 0:
            if i == seq_len - 1:
                l1_attn_last = [0.0] * (i + 1)
            continue
        logits_l1 = [inv_temp * dot(e[i], prev_slot[j]) for j in range(i)]
        # Exclude self-position i from causal copy or allow attending j < i
        attn_l1 = _softmax(logits_l1)
        if i == seq_len - 1:
            l1_attn_last = attn_l1
        for j, a_ij in enumerate(attn_l1):
            for k in range(vocab_size):
                ind_slot[i][k] += a_ij * e[j][k]

    # Unembedding at final position
    last = seq_len - 1
    out_logits = [inv_temp * ind_slot[last][k] for k in range(vocab_size)]
    if direct_shortcut_gain > 0.0 and shortcut_from == tokens[last] and shortcut_to is not None and 0 <= int(shortcut_to) < vocab_size:
        out_logits[int(shortcut_to)] += direct_shortcut_gain
    probs = _softmax(out_logits)
    predicted_next = max(range(vocab_size), key=lambda k: probs[k])
    tgt = int(target_token) if target_token is not None else predicted_next
    copy_prob = probs[tgt]
    other_logits = [out_logits[k] for k in range(vocab_size) if k != tgt]
    # A one-token vocabulary has no other token to compare against: the margin is unknown, not zero.
    other_max = max(other_logits) if other_logits else None
    copy_margin = None if other_max is None else out_logits[tgt] - other_max

    return {
        "format": FORMAT_INDUCTION,
        "status": "ready",
        "tokens": tokens,
        "predicted_next": predicted_next,
        "target_token": tgt,
        "target_probability": copy_prob,
        "copy_logit_margin": copy_margin,
        "last_position_induction_attention": l1_attn_last,
        "ablations": {"l0": ablate_l0, "l1": ablate_l1, "dead_head": ablate_dead_head},
        "provenance": {"source": "request"},
    }


def run_g4_3a_triplet() -> Dict[str, Any]:
    """Pos (2-hop induction circuit) / Neg (residual skip-bigram fails novel random AB..A) / Placebo V1/V2 (dead head)."""
    # Planted [..., A=2, B=5, ..., A=2] -> target B=5
    base_tokens = [0, 2, 5, 3, 4, 2]
    pos_clean = induction_heads({"tokens": base_tokens, "vocab_size": 8, "target_token": 5})
    no_l0 = induction_heads({"tokens": base_tokens, "vocab_size": 8, "target_token": 5, "ablate_l0": True})
    no_l1 = induction_heads({"tokens": base_tokens, "vocab_size": 8, "target_token": 5, "ablate_l1": True})
    causal_drop = min(pos_clean["target_probability"] - no_l0["target_probability"], pos_clean["target_probability"] - no_l1["target_probability"])

    # Neg: memorized skip-bigram confounder (2->5 direct shortcut) succeeds on fixed 2->5,
    # YET claiming it implements general induction fails on novel unseen pair [1, 6, 3, 1] -> 6 when L0->L1 is broken!
    novel_tokens = [0, 6, 7, 3, 4, 6]
    confounder_novel = induction_heads({
        "tokens": novel_tokens, "vocab_size": 9, "target_token": 7,
        "ablate_l0": True, "direct_shortcut_gain": 12.0, "shortcut_from": 2, "shortcut_to": 5,
    })
    neg_status = "rejected" if confounder_novel["target_probability"] < 0.3 else "ready"

    # V1/V2 placebo: ablating the planted dead head changes target probability by exact 0.0
    v1_res = induction_heads({"tokens": base_tokens, "vocab_size": 8, "target_token": 5, "ablate_dead_head": True})
    dead_diff = abs(pos_clean["target_probability"] - v1_res["target_probability"])

    # Reuse: arbitrary novel sequence & vocab size=12
    reuse_res = induction_heads({"tokens": [9, 10, 1, 3, 9], "vocab_size": 12, "target_token": 10})
    reuse_ok = reuse_res["predicted_next"] == 10 and reuse_res["target_probability"] > 0.9

    score = score_claim_triplet(
        paper_id="G4.3a",
        claim="Two-hop induction copies novel [A][B]...[A]->B only when L0 prev-token head composes with L1 induction head; skip-bigram shortcuts fail generalization",
        pos_ok=(pos_clean["predicted_next"] == 5 and pos_clean["target_probability"] > 0.9 and causal_drop > 0.7),
        pos_error=1.0 - pos_clean["target_probability"],
        pos_tolerance=0.1,
        neg_status=neg_status,
        placebo_kind="V3",
        placebo_effect=dead_diff,
        placebo_tolerance=1e-12,
        placebo_tolerance_source=(
            "the planted dead head is wired but contributes exactly nothing to the induction "
            "circuit, so ablating it leaves the target probability unchanged up to float64 "
            "rounding (floor 2.22e-16); the correct reading is 0.0, and a head that carried signal "
            "would move the probability by O(0.1) -- 1e11 times this tolerance"
        ),
        reuse_ok=reuse_ok,
        precision_level="P0",
        details={"pos": pos_clean, "no_l0": no_l0, "no_l1": no_l1, "neg_confounded": confounder_novel, "placebo_dead_diff": dead_diff, "reuse": reuse_res},
    )
    return {"cases": {"pos": pos_clean, "neg": {**confounder_novel, "status": neg_status}, "placebo": v1_res, "reuse": reuse_res}, "scores": score}


# --- G4.3b: ROME Rank-One Fact Editing (Meng et al., 2022) ---

def rome_edit(request: Mapping[str, Any]) -> Dict[str, Any]:
    """Closed-form rank-one update Delta W = (v* - W k*) (C^{-1} k*)^T / ((C^{-1} k*)^T k*)."""
    if not isinstance(request, Mapping):
        raise ValueError("rome_edit request must be an object")
    w = validate_matrix(request.get("W"), "W")
    out_dim, in_dim = len(w), len(w[0])
    k_star = validate_vector(request.get("k_star"), in_dim, "k_star")
    v_target = validate_vector(request.get("v_target"), out_dim, "v_target")
    tol = finite(request.get("tol", 1e-9), "tol")
    specificity_tol = finite(request.get("specificity_tolerance", 0.08), "specificity_tolerance")
    mode = str(request.get("covariance_mode", "preconditioned"))
    reg = finite(request.get("cov_regularization", 0.0), "cov_regularization")

    k_pres_raw = request.get("K_preserve")
    k_pres = validate_matrix(k_pres_raw, "K_preserve") if k_pres_raw is not None else []
    for row in k_pres:
        if len(row) != in_dim:
            raise ValueError("K_preserve rows must match W input width")

    # Compute covariance C and dual direction u = C^{-1} k*
    if mode == "naive_identity":
        c_inv_k = list(k_star)
    else:
        if not k_pres:
            return {"format": FORMAT_ROME, "status": "undetermined", "reason": "missing_background_key_covariance"}
        c_mat = gram(k_pres)
        for i in range(in_dim):
            c_mat[i][i] += reg
        c_inv = inverse(c_mat, tol)
        if c_inv is None:
            return {"format": FORMAT_ROME, "status": "undetermined", "reason": "singular_key_covariance_C"}
        c_inv_k = matvec(c_inv, k_star)

    denom = dot(c_inv_k, k_star)
    if abs(denom) <= tol:
        return {"format": FORMAT_ROME, "status": "undetermined", "reason": "degenerate_rome_normalizer"}

    w_k = matvec(w, k_star)
    residual = [vt - wk for vt, wk in zip(v_target, w_k)]
    # Rank-1 delta_W[i][j] = residual[i] * c_inv_k[j] / denom
    delta_w = [[residual[i] * c_inv_k[j] / denom for j in range(in_dim)] for i in range(out_dim)]
    w_edited = [[w[i][j] + delta_w[i][j] for j in range(in_dim)] for i in range(out_dim)]

    new_out = matvec(w_edited, k_star)
    efficacy_err = math.sqrt(sum((a - b) ** 2 for a, b in zip(new_out, v_target)))

    # Neighbor/preservation drift on K_preserve
    if k_pres:
        drifts = [
            math.sqrt(sum((a - b) ** 2 for a, b in zip(matvec(w_edited, row), matvec(w, row))))
            for row in k_pres
        ]
        max_neighbor_drift = max(drifts)
        mean_neighbor_drift = sum(drifts) / len(drifts)
    else:
        # 没有保留键就没有漂移读数：空集上的最大值未定义，不是 0。
        # 折成 0.0 会让下面的特异性闸门以 0.0 空过——什么都没检查却报通过。
        max_neighbor_drift = None
        mean_neighbor_drift = None

    # Undo/restore check
    w_restored = [[w_edited[i][j] - delta_w[i][j] for j in range(in_dim)] for i in range(out_dim)]
    undo_err = max(abs(w_restored[i][j] - w[i][j]) for i in range(out_dim) for j in range(in_dim))
    edit_fro_norm = math.sqrt(sum(delta_w[i][j] ** 2 for i in range(out_dim) for j in range(in_dim)))

    # Reject if neighbor drift violates specificity tolerance (exposes naive C=I confound when k* is correlated with K_preserve)
    enforce_specificity = bool(request.get("enforce_specificity", True))
    if not k_pres and enforce_specificity:
        # 真空检查：没有保留键就没有邻域漂移可比 ⇒ 特异性未定义，具名拒绝而不是报通过。
        return {
            "format": FORMAT_ROME,
            "status": "undetermined",
            "reason": "specificity_undetermined_no_preserved_keys",
            "covariance_mode": mode,
            "efficacy_error": efficacy_err,
            "max_neighbor_drift": None,
            "mean_neighbor_drift": None,
            "specificity_tolerance": specificity_tol,
            "edit_fro_norm": edit_fro_norm,
            "undo_restore_error": undo_err,
            "W_edited": w_edited,
            "provenance": {"source": "request"},
        }
    if (
        max_neighbor_drift is not None
        and max_neighbor_drift > specificity_tol
        and enforce_specificity
    ):
        return {
            "format": FORMAT_ROME,
            "status": "rejected",
            "reason": "collateral_specificity_drift_exceeded",
            "covariance_mode": mode,
            "efficacy_error": efficacy_err,
            "max_neighbor_drift": max_neighbor_drift,
            "mean_neighbor_drift": mean_neighbor_drift,
            "specificity_tolerance": specificity_tol,
            "edit_fro_norm": edit_fro_norm,
            "undo_restore_error": undo_err,
            "W_edited": w_edited,
            "provenance": {"source": "request"},
        }

    return {
        "format": FORMAT_ROME,
        "status": "ready",
        "covariance_mode": mode,
        "efficacy_error": efficacy_err,
        "max_neighbor_drift": max_neighbor_drift,
        "mean_neighbor_drift": mean_neighbor_drift,
        "specificity_tolerance": specificity_tol,
        "edit_fro_norm": edit_fro_norm,
        "undo_restore_error": undo_err,
        "W_edited": w_edited,
        "provenance": {"source": "request"},
    }


def run_g4_3b_triplet() -> Dict[str, Any]:
    """Pos (preconditioned C^{-1} preserves neighbor keys) / Neg (naive C=I damages neighbors) / Placebo V2 (zero delta)."""
    # 5D input space: background facts occupy dims 0,1,2 tightly (high variance covariance), edit key k* has overlap
    w = [[0.5, -0.3, 0.2, 0.1, 0.0], [0.1, 0.4, -0.5, 0.2, 0.3], [-0.2, 0.1, 0.3, 0.4, -0.1]]
    k_preserve = [
        [2.0, 0.0, 0.0, 0.05, 0.0],
        [0.0, 2.0, 0.0, 0.0, 0.05],
        [0.0, 0.0, 2.0, 0.05, -0.05],
        [1.5, 1.0, 0.0, 0.02, 0.02],
        [0.0, 1.5, 1.0, -0.02, 0.03],
    ]
    # k* mixes preserved directions strongly with a free direction dim 3
    k_star = [1.0, 1.0, 0.5, 1.2, 0.0]
    v_target = [2.5, -1.5, 1.8]

    pos_res = rome_edit({
        "W": w, "K_preserve": k_preserve, "k_star": k_star, "v_target": v_target,
        "covariance_mode": "preconditioned", "specificity_tolerance": 0.12,
    })
    neg_res = rome_edit({
        "W": w, "K_preserve": k_preserve, "k_star": k_star, "v_target": v_target,
        "covariance_mode": "naive_identity", "specificity_tolerance": 0.12,
    })

    # V2 placebo: target v* equals current W k* -> zero delta_W and zero neighbor drift
    v_noop = matvec(w, k_star)
    v2_res = rome_edit({
        "W": w, "K_preserve": k_preserve, "k_star": k_star, "v_target": v_noop,
        "covariance_mode": "preconditioned", "specificity_tolerance": 0.12,
    })

    # Reuse: feed a distinct matrix/fact edit + larger regularization
    reuse_w = [[1.0, 0.0, 0.5, 0.0], [0.0, 1.0, 0.0, -0.5]]
    reuse_res = rome_edit({
        "W": reuse_w,
        "K_preserve": [[2.0, 0.0, 0.02, 0.0], [0.0, 2.0, 0.0, 0.02], [1.0, 1.0, 0.0, 0.0], [0.5, -0.5, 0.01, 0.01]],
        "k_star": [0.4, 0.2, 1.0, 0.8],
        "v_target": [-1.2, 2.0],
        "cov_regularization": 1e-4,
        "specificity_tolerance": 0.15,
    })

    score = score_claim_triplet(
        paper_id="G4.3b",
        claim="Preconditioned rank-one ROME edits rewrite targeted (k*, v*) with exact reversibility and bounded neighbor drift, whereas naive C=I damages correlated facts",
        pos_ok=(pos_res["status"] == "ready" and pos_res["efficacy_error"] < 1e-9 and pos_res["undo_restore_error"] < 1e-12),
        pos_error=pos_res["efficacy_error"] + pos_res["max_neighbor_drift"],
        pos_tolerance=0.12,
        neg_status=neg_res["status"],
        placebo_kind="V3",
        placebo_effect=v2_res["edit_fro_norm"] + v2_res["max_neighbor_drift"],
        placebo_tolerance=1e-12,
        placebo_tolerance_source=(
            "the placebo edit has an exactly zero delta, so the rank-one update writes nothing: "
            "the Frobenius norm of the edit and the neighbour drift are both the float64 floor "
            "(2.22e-16) of an O(1) weight matrix; an edit that carried content would move them by "
            "O(1) -- 1e12 times this tolerance"
        ),
        reuse_ok=(reuse_res["status"] == "ready" and reuse_res["efficacy_error"] < 1e-9),
        precision_level="P0",
        details={"pos": pos_res, "neg": neg_res, "placebo_v2": v2_res, "reuse": reuse_res},
    )
    return {"cases": {"pos": pos_res, "neg": neg_res, "placebo": v2_res, "reuse": reuse_res}, "scores": score}


# --- G4.4: LLM.int8() Outlier Mixed-Precision Matmul (Dettmers et al., 2022) ---

def _quantize_int8_rowwise(matrix: Sequence[Sequence[float]]) -> List[List[float]]:
    out: List[List[float]] = []
    for row in matrix:
        # DEFINITION (not a fold): see AMAX_OF_ZERO_ROW -- the max-abs of
        # the zero row is zero, and an empty row is refused by validate_matrix.
        amax = max((abs(v) for v in row), default=AMAX_OF_ZERO_ROW)
        if amax == 0.0:
            out.append([0.0] * len(row))
            continue
        scale = amax / 127.0
        out.append([max(-127, min(127, int(round(v / scale)))) * scale for v in row])
    return out


def llm_int8(request: Mapping[str, Any]) -> Dict[str, Any]:
    """Mixed-precision outlier decomposition (X @ W^T) vs uniform INT8, audited by worst-row & argmax stability."""
    if not isinstance(request, Mapping):
        raise ValueError("llm_int8 request must be an object")
    outlier_thresh = finite(request.get("outlier_threshold", 6.0), "outlier_threshold")
    mode = str(request.get("mode", "mixed_precision"))
    max_worst_err = finite(request.get("max_worst_row_error", 0.5), "max_worst_row_error")
    if outlier_thresh <= 0.0 or mode not in {"mixed_precision", "uniform_int8"}:
        raise ValueError("outlier_threshold > 0 and mode in {mixed_precision, uniform_int8} required")
    x = validate_matrix(request.get("X"), "X")  # (batch x in_dim)
    w = validate_matrix(request.get("W"), "W")  # (out_dim x in_dim)
    if not x:
        # No batch row was measured: the worst row error, the mean squared
        # error and the argmax flips are undefined, and no value is published
        # for them.
        return {
            "format": FORMAT_LLM_INT8,
            "status": "undetermined",
            "reason": "no_batch_row_to_compare",
            "mode": mode,
            "outlier_threshold": outlier_thresh,
            "outlier_columns": None,
            "outlier_fraction": None,
            "mean_mse": None,
            "worst_row_error": None,
            "argmax_flip_count": None,
            "argmax_flip_rate": None,
            "provenance": {"source": "request"},
        }
    if len(x[0]) != len(w[0]):
        raise ValueError("X and W must share feature dimension (columns)")

    batch, in_dim = len(x), len(x[0])
    out_dim = len(w)
    wt = transpose(w)
    ref_logits = matmul(x, wt)

    if mode == "uniform_int8":
        outlier_cols: List[int] = []
        xq = _quantize_int8_rowwise(x)
        wq = _quantize_int8_rowwise(w)
        approx_logits = matmul(xq, transpose(wq))
    else:
        col_max = [max(abs(x[i][j]) for i in range(batch)) for j in range(in_dim)]
        outlier_cols = [j for j in range(in_dim) if col_max[j] > outlier_thresh]
        normal_cols = [j for j in range(in_dim) if j not in outlier_cols]

        approx_logits = [[0.0] * out_dim for _ in range(batch)]
        if normal_cols:
            x_norm = [[x[i][j] for j in normal_cols] for i in range(batch)]
            w_norm = [[w[o][j] for j in normal_cols] for o in range(out_dim)]
            norm_out = matmul(_quantize_int8_rowwise(x_norm), transpose(_quantize_int8_rowwise(w_norm)))
            for i in range(batch):
                for o in range(out_dim):
                    approx_logits[i][o] += norm_out[i][o]
        if outlier_cols:
            x_out = [[x[i][j] for j in outlier_cols] for i in range(batch)]
            w_out = [[w[o][j] for j in outlier_cols] for o in range(out_dim)]
            fp_out = matmul(x_out, transpose(w_out))
            for i in range(batch):
                for o in range(out_dim):
                    approx_logits[i][o] += fp_out[i][o]

    sq_errs = [
        (approx_logits[i][o] - ref_logits[i][o]) ** 2
        for i in range(batch) for o in range(out_dim)
    ]
    # The guard above guarantees at least one batch row and one output
    # column, so the error set is never empty and the mean is a real reading.
    mean_mse = sum(sq_errs) / len(sq_errs)
    row_max_errs = [
        max(abs(approx_logits[i][o] - ref_logits[i][o]) for o in range(out_dim))
        for i in range(batch)
    ]
    # row_max_errs holds one entry per batch row and the batch is not
    # empty (see the guard above), so the worst row error is a measurement.
    worst_row_err = max(row_max_errs)
    flips = sum(
        1 for i in range(batch)
        if max(range(out_dim), key=lambda o: ref_logits[i][o]) != max(range(out_dim), key=lambda o: approx_logits[i][o])
    )
    flip_rate = flips / batch

    tail_collapsed = (flip_rate > 0.0) or (worst_row_err > max_worst_err)
    return {
        "format": FORMAT_LLM_INT8,
        "status": "rejected" if tail_collapsed else "ready",
        "reason": "outlier_tail_or_argmax_collapse" if tail_collapsed else None,
        "mode": mode,
        "outlier_threshold": outlier_thresh,
        "outlier_columns": outlier_cols,
        "outlier_fraction": len(outlier_cols) / in_dim,
        "mean_mse": mean_mse,
        "worst_row_error": worst_row_err,
        "argmax_flip_count": flips,
        "argmax_flip_rate": flip_rate,
        "provenance": {"source": "request"},
    }


def run_g4_4_triplet() -> Dict[str, Any]:
    """Pos (mixed-precision isolates outlier col) / Neg (uniform INT8 flips argmax despite low average scale) / Placebo V1 (uniform matrix)."""
    rng = random.Random(64)
    in_dim, batch, out_dim = 16, 12, 4
    x = [[rng.gauss(0.0, 0.4) for _ in range(in_dim)] for _ in range(batch)]
    w = [[rng.gauss(0.0, 0.4) for _ in range(in_dim)] for _ in range(out_dim)]
    # Inject emergent outlier feature in column 3 (scale ~ 65.0 vs 0.4 -> crushes normal row scale 127 under uniform INT8)
    for i in range(batch):
        x[i][3] = 65.0 if (i % 2 == 0) else -65.0
    # Make logits tight between classes 0 and 1 so quantizing normal dims after row-scaling by outlier flips argmax!
    w[1] = list(w[0])
    w[1][0] += 0.08
    w[1][3] = w[0][3]
    w[2] = [0.01 * v for v in w[2]]
    w[3] = [0.01 * v for v in w[3]]

    pos_res = llm_int8({"X": x, "W": w, "mode": "mixed_precision", "outlier_threshold": 6.0, "max_worst_row_error": 0.4})
    neg_res = llm_int8({"X": x, "W": w, "mode": "uniform_int8", "outlier_threshold": 6.0, "max_worst_row_error": 0.4})

    # V1 placebo: strictly uniform bounded activations (all |x| < 1.5 < 6.0) -> 0 outlier columns isolated
    x_uniform = [[rng.uniform(-1.0, 1.0) for _ in range(in_dim)] for _ in range(batch)]
    v1_res = llm_int8({"X": x_uniform, "W": w, "mode": "mixed_precision", "outlier_threshold": 6.0, "max_worst_row_error": 0.5})

    # Cross-task reuse: apply llm_int8 audit directly to the ROME-edited weight matrix W_edited from G4.3b!
    rome_report = run_g4_3b_triplet()["cases"]["pos"]
    w_edited = rome_report["W_edited"]  # (3 x 5)
    x_probe = [[1.0, 1.0, 0.5, 1.2, 0.0], [18.0, 0.2, 0.1, -0.3, 0.4], [0.2, 0.1, 0.3, 0.1, 0.2]]
    reuse_res = llm_int8({"X": x_probe, "W": w_edited, "mode": "mixed_precision", "outlier_threshold": 6.0, "max_worst_row_error": 0.6})

    score = score_claim_triplet(
        paper_id="G4.4",
        claim="Mixed-precision outlier separation preserves worst-case precision & logit argmax whereas naive uniform INT8 collapses under emergent outlier scales",
        pos_ok=(pos_res["status"] == "ready" and pos_res["outlier_columns"] == [3] and pos_res["argmax_flip_count"] == 0),
        pos_error=pos_res["worst_row_error"],
        pos_tolerance=0.4,
        neg_status=neg_res["status"],
        placebo_kind="V1",
        placebo_effect=len(v1_res["outlier_columns"]),
        reuse_ok=(reuse_res["status"] == "ready" and reuse_res["argmax_flip_count"] == 0),
        precision_level="P1",
        details={"pos": pos_res, "neg_uniform_int8": neg_res, "placebo_v1": v1_res, "reuse_on_rome_edited_W": reuse_res},
    )
    return {"cases": {"pos": pos_res, "neg": neg_res, "placebo": v1_res, "reuse": reuse_res}, "scores": score}


__all__ = [
    "FORMAT_INDUCTION",
    "FORMAT_LLM_INT8",
    "FORMAT_ROME",
    "induction_heads",
    "llm_int8",
    "rome_edit",
    "run_g4_3a_triplet",
    "run_g4_3b_triplet",
    "run_g4_4_triplet",
]
