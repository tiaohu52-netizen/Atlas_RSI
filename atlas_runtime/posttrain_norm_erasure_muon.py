"""Muon 正交化：Newton-Schulz 极分解近似的正交性证据。"""

from __future__ import annotations
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from atlas_runtime.specimens.papers._linalg import dot, finite, gram, matmul, matvec, solve_linear, sym_eig_jacobi, transpose, validate_matrix, validate_vector
from atlas_runtime.specimens.papers.spec import score_claim_triplet
from .posttrain_norm_erasure_formats import FORMAT_MUON

def _newton_schulz_polar(g_mat: Sequence[Sequence[float]], iters: int = 10) -> List[List[float]]:
    """5th-order odd polynomial Newton-Schulz polar orthogonalization (exact fixed point p(1)=1)."""
    a, b, c = 15.0 / 8.0, -10.0 / 8.0, 3.0 / 8.0
    rows = len(g_mat)
    cols = len(g_mat[0])
    transposed = rows > cols
    x = transpose(g_mat) if transposed else [list(r) for r in g_mat]
    frob = math.sqrt(sum(v * v for row in x for v in row))
    if frob <= 1e-15:
        return [[0.0] * cols for _ in range(rows)]
    x = [[v / frob for v in row] for row in x]
    for _ in range(iters):
        # Gram A = X X^T (small side x small side)
        xt = transpose(x)
        gram_a = matmul(x, xt)
        gram_b = matmul(gram_a, gram_a)
        ax = matmul(gram_a, x)
        bx = matmul(gram_b, x)
        x = [[a * x[i][j] + b * ax[i][j] + c * bx[i][j] for j in range(len(x[0]))] for i in range(len(x))]
    return transpose(x) if transposed else x

def muon_orthogonal(request: Mapping[str, Any]) -> Dict[str, Any]:
    """Optimize ill-conditioned matrix least-squares min_W 0.5||A W - B||_F^2 via Muon polar steps vs GD."""
    if not isinstance(request, Mapping):
        raise ValueError("muon_orthogonal request must be an object")
    a_mat = validate_matrix(request.get("A", [[10.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 0.25]]), "A")
    m_rows, d_in = len(a_mat), len(a_mat[0])
    w_true = validate_matrix(request.get("W_true", [[1.2, -0.8], [0.5, 1.4], [-1.0, 0.6]]), "W_true")
    if len(w_true) != d_in:
        raise ValueError("W_true row count must match A column count")
    d_out = len(w_true[0])
    b_mat = validate_matrix(request["B"], "B") if "B" in request else matmul(a_mat, w_true)
    if len(b_mat) != m_rows or len(b_mat[0]) != d_out:
        raise ValueError("B shape incompatible with A and W_true")

    mode = str(request.get("mode", "muon_ns"))
    steps = int(request.get("steps", 60))
    ns_iters = int(request.get("ns_iters", 10))
    tol = finite(request.get("residual_tolerance", 0.08), "residual_tolerance")
    param_tol = finite(request.get("param_tolerance", 0.25), "param_tolerance")
    if mode not in {"muon_ns", "gd"} or steps <= 0 or ns_iters <= 0 or tol <= 0.0 or param_tol <= 0.0:
        raise ValueError("mode in {muon_ns, gd}, steps > 0, ns_iters > 0, tolerances > 0 required")

    ata = gram(a_mat)
    evals, _ = sym_eig_jacobi(ata)
    l_max = max(evals, default=1.0)
    l_min = max(min(evals, default=1e-12), 1e-12)
    cond = math.sqrt(l_max / l_min)
    gd_contraction = (cond - 1.0) / (cond + 1.0)

    w = [[0.0] * d_out for _ in range(d_in)]
    at = transpose(a_mat)
    b_norm = max(math.sqrt(sum(v * v for row in b_mat for v in row)), 1e-12)

    lr = finite(request.get("lr", 0.08 if mode == "muon_ns" else 1.8 / max(l_max, 1e-12)), "lr")
    momentum = finite(request.get("momentum", 0.5 if mode == "muon_ns" else 0.0), "momentum")
    if momentum < 0.0 or momentum >= 1.0:
        raise ValueError("momentum must be in [0, 1)")
    vel = [[0.0] * d_out for _ in range(d_in)]
    orth_err = 0.0
    first_step_null_col_norm = None

    for step_idx in range(steps):
        res = matmul(a_mat, w)
        diff = [[res[i][j] - b_mat[i][j] for j in range(d_out)] for i in range(m_rows)]
        grad = matmul(at, diff)
        if mode == "muon_ns":
            vel = [[momentum * vel[i][j] + grad[i][j] for j in range(d_out)] for i in range(d_in)]
            upd = _newton_schulz_polar(vel, iters=ns_iters)
            step_lr = lr * max(0.05, 1.0 - 0.85 * (step_idx / steps))
            if step_idx == 0 or step_idx == steps - 1:
                # Partial-isometry polar identity: ||U (U^T U) - U||_F == 0 for any rank!
                utu = matmul(transpose(upd), upd)
                u_utu = matmul(upd, utu)
                step_orth_err = math.sqrt(sum((u_utu[i][j] - upd[i][j]) ** 2 for i in range(d_in) for j in range(d_out)))
                orth_err = max(orth_err, step_orth_err)
            if step_idx == 0 and "null_col_idx" in request:
                nci = int(request["null_col_idx"])
                if nci < 0 or nci >= d_out:
                    raise ValueError(f"null_col_idx {nci} out of range [0, {d_out})")
                first_step_null_col_norm = math.sqrt(sum(upd[r][nci] ** 2 for r in range(d_in)))
            w = [[w[i][j] - step_lr * upd[i][j] for j in range(d_out)] for i in range(d_in)]
        else:
            if step_idx == 0 and "null_col_idx" in request:
                nci = int(request["null_col_idx"])
                if nci < 0 or nci >= d_out:
                    raise ValueError(f"null_col_idx {nci} out of range [0, {d_out})")
                first_step_null_col_norm = math.sqrt(sum(grad[r][nci] ** 2 for r in range(d_in)))
            w = [[w[i][j] - lr * grad[i][j] for j in range(d_out)] for i in range(d_in)]

    final_res = matmul(a_mat, w)
    rel_residual = math.sqrt(
        sum((final_res[i][j] - b_mat[i][j]) ** 2 for i in range(m_rows) for j in range(d_out))
    ) / b_norm
    param_error = math.sqrt(
        sum((w[i][j] - w_true[i][j]) ** 2 for i in range(d_in) for j in range(d_out))
    ) / max(math.sqrt(sum(v * v for row in w_true for v in row)), 1e-12)

    ok = rel_residual <= tol and param_error <= param_tol
    return {
        "format": FORMAT_MUON,
        "status": "ready" if ok else "rejected",
        "reason": None if ok else "unpreconditioned_gd_stalls_on_ill_conditioned_modes",
        "mode": mode,
        "condition_number": cond,
        "gd_contraction_factor": gd_contraction,
        "relative_residual": rel_residual,
        "relative_param_error": param_error,
        "polar_orthogonality_error": orth_err,
        "null_col_update_norm": first_step_null_col_norm,
        "provenance": {"source": "request"},
    }

def run_g6_3_triplet() -> Dict[str, Any]:
    """Pos (Muon Newton-Schulz beats ill-conditioning) / Neg (vanilla GD stalls) / V1 (zero-grad column)."""
    a_mat = [[9.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 0.2]]  # cond = 45
    w_true = [[1.1, -0.7], [0.6, 1.2], [-0.9, 0.5]]
    pos_res = muon_orthogonal({"A": a_mat, "W_true": w_true, "mode": "muon_ns", "steps": 90, "lr": 0.08, "momentum": 0.5, "residual_tolerance": 0.06, "param_tolerance": 0.12})
    neg_res = muon_orthogonal({"A": a_mat, "W_true": w_true, "mode": "gd", "steps": 90, "residual_tolerance": 0.06, "param_tolerance": 0.12})
    w_v1 = [[1.1, -0.7, 0.0], [0.6, 1.2, 0.0], [-0.9, 0.5, 0.0]]  # col 2 is zero target -> V1 null col
    v1_res = muon_orthogonal({"A": a_mat, "W_true": w_v1, "mode": "muon_ns", "steps": 20, "null_col_idx": 2})

    # Cross-task reuse: non-diagonal ill-conditioned rotated matrix A (4x3)
    a_reuse = [[6.0, 2.0, 0.0], [2.0, 6.0, 0.0], [0.0, 0.0, 0.35], [0.5, -0.5, 0.1]]
    w_reuse = [[0.8, -0.4], [-0.6, 1.0], [1.2, 0.7]]
    reuse_res = muon_orthogonal({"A": a_reuse, "W_true": w_reuse, "mode": "muon_ns", "steps": 90, "lr": 0.08, "momentum": 0.5, "residual_tolerance": 0.08, "param_tolerance": 0.18})

    score = score_claim_triplet(
        paper_id="G6.3",
        claim="Newton-Schulz polar orthogonalized updates equalize singular-direction progress on ill-conditioned matrix objectives where unpreconditioned GD stalls",
        pos_ok=pos_res["status"] == "ready" and pos_res["polar_orthogonality_error"] <= 0.05,
        pos_error=pos_res["relative_param_error"],
        pos_tolerance=0.12,
        neg_status=neg_res["status"],
        placebo_kind="V3",
        placebo_effect=v1_res["null_col_update_norm"],
        placebo_tolerance=1e-12,
        placebo_tolerance_source=(
            "the third column of the target is exactly zero, so its Newton-Schulz update stays "
            "exactly zero and its update norm is the float64 floor (2.22e-16) of an O(1) matrix; a "
            "null column that had received signal would move by O(1) -- 1e12 times this tolerance"
        ),
        reuse_ok=reuse_res["status"] == "ready",
        precision_level="P1",
        details={"pos": pos_res, "neg": neg_res, "placebo_v1": v1_res, "reuse": reuse_res},
    )
    return {"cases": {"pos": pos_res, "neg": neg_res, "placebo": v1_res, "reuse": reuse_res}, "scores": score}
