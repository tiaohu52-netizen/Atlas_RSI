"""Bridge calibrated paper algorithms & Diff-Certification directly onto live/real layers.

Supports both standalone caller weights/activations and resident `LiveGeneration` Torch models:
- `diff_certify`: Layer-wise spectral + F1 affine interval perturbation bound for a weight edit,
  quantization, or LoRA diff; certifies discrete margin preservation (P1) or emits P0/P3 verdicts.
- `leace_audit`: Collects activations from a named PyTorch module (or explicit matrix `H`) and runs
  covariance-whitened LEACE concept erasure to audit linear concept probeability before/after.
- `rome_propose`: Computes a covariance-preconditioned rank-one ROME weight patch from live
  or supplied `W`, including undo/specificity checks and an `edit`-ready delta payload.
- `outlier_int8_audit`: Audits emergent outlier row tails (`llm_int8`) on live parameter slices.
- `hybrid_margin_probe`: Runs `transformer_hybrid.certify_hybrid_margin` on discrete x continuous rolls.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from atlas_runtime.specimens.papers._linalg import matvec, validate_matrix, validate_vector
from atlas_runtime.specimens.papers.certifiability_collapse import lipschitz_margin
from atlas_runtime.specimens.papers.llm_mechanisms import llm_int8, rome_edit
from atlas_runtime.specimens.papers.llm_posttrain_norm_erasure import leace_erasure
from atlas_runtime.specimens.transformer_hybrid import _fro_norm as frobenius_norm, _spectral_bound, certify_hybrid_margin

FORMAT_DIFF_CERT = "atlas-live-diff-certification-v1"


def _sub_mat(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> List[List[float]]:
    if len(a) != len(b) or (a and len(a[0]) != len(b[0])):
        raise ValueError("weight matrices before/after must have matching shapes")
    return [[float(x) - float(y) for x, y in zip(r_a, r_b)] for r_a, r_b in zip(a, b)]


def _extract_named_param_2d(live: Any, param_name: str, max_rows: int = 32, max_cols: int = 32) -> List[List[float]]:
    if live is None or not hasattr(live, "model"):
        raise ValueError(f"parameter {param_name!r} requires a loaded live model or explicit matrix `W`")
    if hasattr(live.model, "named_parameters_2d"):
        params = live.model.named_parameters_2d()
        if param_name not in params:
            raise ValueError(f"unknown live parameter {param_name!r}")
        mat = params[param_name]
        r = min(len(mat), max_rows)
        c = min(len(mat[0]), max_cols) if mat else 0
        return [[float(v) for v in row[:c]] for row in mat[:r]]
    for name, param in live.model.named_parameters():
        if name == param_name:
            if param.ndim != 2:
                raise ValueError(f"parameter {param_name!r} must be 2D, got shape {list(param.shape)}")
            r = min(param.shape[0], max_rows)
            c = min(param.shape[1], max_cols)
            return [[float(v) for v in row] for row in param.detach()[:r, :c].cpu().tolist()]
    raise ValueError(f"unknown live parameter {param_name!r}")


def _capture_module_activations(
    live: Any,
    module_name: str,
    input_ids_batch: Sequence[Sequence[int]],
) -> List[List[float]]:
    if live is None or not hasattr(live, "model"):
        raise ValueError("capturing module activations requires an active live model")
    if not input_ids_batch:
        raise ValueError("input_ids_batch must be non-empty")

    if hasattr(live.model, "attach_hook_bus"):
        from atlas_runtime.hooks import HookBus, model_hooks

        captured: List[List[float]] = []
        bus = HookBus()

        def _cap(ctx: Any) -> None:
            vec = ctx.output
            if isinstance(vec, (list, tuple)) and vec and isinstance(vec[0], (list, tuple)):
                captured.append([float(v) for v in vec[-1]])
            elif isinstance(vec, (list, tuple)):
                captured.append([float(v) for v in vec])

        # Capture last token position per sequence
        seq_captures: List[List[float]] = []
        bus.register("post_forward", _cap, target=module_name)
        with model_hooks(live.model, bus):
            for seq in input_ids_batch:
                captured.clear()
                live.model.forward([int(t) for t in seq], use_cache=False)
                if not captured:
                    raise ValueError(f"unknown live module or no output captured for {module_name!r}")
                seq_captures.append(list(captured[-1]))
        return seq_captures

    import torch

    target_mod = None
    for name, mod in live.model.named_modules():
        if name == module_name:
            target_mod = mod
            break
    if target_mod is None:
        raise ValueError(f"unknown live module {module_name!r}")

    captured_torch: List[List[float]] = []

    def hook(_mod: Any, _inp: Any, out: Any) -> None:
        tensor = out[0] if isinstance(out, tuple) else out
        # [batch, seq, dim] or [batch, dim] -> last token per batch element
        last = tensor[:, -1, :] if tensor.ndim == 3 else tensor
        for row in last.detach().cpu().double().tolist():
            captured_torch.append([float(v) for v in row])

    handle = target_mod.register_forward_hook(hook)
    try:
        with torch.no_grad():
            for seq in input_ids_batch:
                ids = torch.tensor([[int(t) for t in seq]], device=live.device, dtype=torch.long)
                live.model(ids)
    finally:
        handle.remove()
    return captured_torch


def _shown(value) -> str:
    """Optional[float] 的显示：缺测写 missing，不写一个假的数值。"""
    return "missing" if value is None else format(value, ".4g")


def _mechanism_card(
    *,
    probe_kind: str,
    precision: str,
    status: str,
    margin_to_flip: Optional[float] = None,
    interval_lower: Optional[float] = None,
    interval_upper: Optional[float] = None,
    dominant_axes: Optional[List[str]] = None,
    counterexample: Optional[str] = None,
) -> Dict[str, Any]:
    return {
        "probe_kind": probe_kind,
        "precision": precision,
        "status": status,
        "margin_to_flip": margin_to_flip,
        "interval_lower": interval_lower,
        "interval_upper": interval_upper,
        "dominant_axes": list(dominant_axes or []),
        "counterexample": counterexample,
    }


def diff_certify(request: Mapping[str, Any], live: Any = None) -> Dict[str, Any]:
    """Certify forward output and discrete-margin bounds across a weight edit or quantization diff."""
    layers_before_raw = request.get("layers_before")
    layers_after_raw = request.get("layers_after")
    if layers_before_raw is None and "w_before" in request and "w_after" in request:
        layers_before_raw = [request["w_before"]]
        layers_after_raw = [request["w_after"]]
    elif layers_before_raw is None and live is not None and "parameter" in request and "delta_w" in request:
        wb = _extract_named_param_2d(live, str(request["parameter"]))
        dw = validate_matrix(request["delta_w"], "delta_w")
        wa = [[wb[r][c] + dw[r][c] for c in range(len(wb[0]))] for r in range(len(wb))]
        layers_before_raw = [wb]
        layers_after_raw = [wa]

    if not isinstance(layers_before_raw, list) or not isinstance(layers_after_raw, list) or not layers_before_raw:
        raise ValueError("diff_certify requires non-empty `layers_before`/`layers_after` or `w_before`/`w_after`")
    if len(layers_before_raw) != len(layers_after_raw):
        raise ValueError("layers_before and layers_after must have equal depth")

    layers_before = [validate_matrix(m, f"layers_before[{i}]") for i, m in enumerate(layers_before_raw)]
    layers_after = [validate_matrix(m, f"layers_after[{i}]") for i, m in enumerate(layers_after_raw)]

    in_dim = len(layers_before[0][0])
    x_raw = request.get("x")
    x = validate_vector(x_raw, in_dim, "x") if x_raw is not None else [1.0 / math.sqrt(in_dim)] * in_dim
    eps = float(request.get("eps", 0.05))
    if not math.isfinite(eps) or eps < 0.0:
        raise ValueError("eps must be >= 0")

    activation = str(request.get("activation", "relu"))
    # F1 affine envelope sensitivity on edited vs reference stack
    lip_before = lipschitz_margin({"layers": layers_before, "x": x, "eps": eps, "activation": activation})
    lip_after = lipschitz_margin({"layers": layers_after, "x": x, "eps": eps, "activation": activation})

    # Forward concrete outputs on reference x + accumulate exact layer delta output bound:
    # ||f'(x) - f(x)||_2 recursively via ||d_{l+1}|| <= ||W'_l|| ||d_l|| + ||W'_l - W_l|| ||h_l||
    h_b = list(x)
    h_a = list(x)
    cumulative_diff_bound = 0.0
    per_layer_deltas: List[Dict[str, float]] = []
    for l_idx, (wb, wa) in enumerate(zip(layers_before, layers_after)):
        dw = _sub_mat(wb, wa)
        dw_spec = _spectral_bound(dw)
        wa_spec = _spectral_bound(wa)
        h_b_norm = math.sqrt(sum(v * v for v in h_b))
        cumulative_diff_bound = wa_spec * cumulative_diff_bound + dw_spec * h_b_norm
        per_layer_deltas.append(
            {
                "layer": float(l_idx),
                "delta_frobenius": frobenius_norm(dw),
                "delta_spectral_bound": dw_spec,
                "cumulative_output_diff_bound": cumulative_diff_bound,
            }
        )
        hb_next = matvec(wb, h_b)
        ha_next = matvec(wa, h_a)
        if l_idx + 1 < len(layers_before) and activation == "relu":
            hb_next = [max(0.0, v) for v in hb_next]
            ha_next = [max(0.0, v) for v in ha_next]
        h_b, h_a = hb_next, ha_next

    concrete_diff = math.sqrt(sum((a - b) ** 2 for a, b in zip(h_a, h_b)))
    logit_gap = request.get("logit_gap")
    total_margin_shift_bound = 2.0 * cumulative_diff_bound
    counterexample: Optional[str] = None
    if logit_gap is not None:
        gap = float(logit_gap)
        if gap <= 0.0:
            raise ValueError("logit_gap must be positive when supplied")
        if concrete_diff * 2.0 >= gap:
            status = "refuted"
            precision = "P0"
            counterexample = f"concrete 2*||df||={2.0*concrete_diff:.4g} >= gap={gap:.4g}"
        elif total_margin_shift_bound < gap:
            status = "certified"
            precision = "P1"
        else:
            status = "undetermined"
            precision = "P3"
        headroom = gap - total_margin_shift_bound
    else:
        status = "certified"
        precision = "P1"
        headroom = None

    top_layer_idx = max(range(len(per_layer_deltas)), key=lambda idx: per_layer_deltas[idx]["delta_spectral_bound"])
    return {
        "format": FORMAT_DIFF_CERT,
        "status": status,
        "precision": precision,
        "sound_output_diff_bound": cumulative_diff_bound,
        "concrete_output_diff": concrete_diff,
        "margin_to_flip_headroom": headroom,
        "before_affine_l2_bound": lip_before["affine_l2_bound"],
        "after_affine_l2_bound": lip_after["affine_l2_bound"],
        "per_layer_deltas": per_layer_deltas,
        "mechanism": _mechanism_card(
            probe_kind="diff_certify",
            precision=precision,
            status=status,
            margin_to_flip=headroom,
            interval_lower=-cumulative_diff_bound,
            interval_upper=cumulative_diff_bound,
            dominant_axes=[f"layer_{top_layer_idx}:d_spec={per_layer_deltas[top_layer_idx]['delta_spectral_bound']:.4g}"],
            counterexample=counterexample,
        ),
    }


def probe_leace_audit(request: Mapping[str, Any], live: Any = None) -> Dict[str, Any]:
    """Audit linear concept probeability and compute LEACE oblique erasure on H or a live module."""
    h_rows = request.get("H")
    if h_rows is None and live is not None and "module_name" in request and "input_ids_batch" in request:
        h_rows = _capture_module_activations(live, str(request["module_name"]), request["input_ids_batch"])
    if h_rows is None:
        raise ValueError("leace_audit requires `H` or (`module_name`, `input_ids_batch`) on a live model")
    z_rows = request.get("Z")
    if z_rows is None:
        raise ValueError("leace_audit requires concept labels matrix `Z`")

    erasure_mode = str(request.get("erasure_mode") or (request["mode"] if request.get("mode") in {"leace", "naive_probe_orth"} else "leace"))
    res = leace_erasure({"H": h_rows, "Z": z_rows, "mode": erasure_mode})
    r2_after = None if res.get("post_erasure_linear_probe_r2") is None else float(res["post_erasure_linear_probe_r2"])
    cov_after = None if res.get("max_abs_post_erasure_cov") is None else float(res["max_abs_post_erasure_cov"])
    status = str(res["status"])
    prec = "P1" if status == "ready" and r2_after is not None and r2_after <= 1e-10 else "P3"
    res["mechanism"] = _mechanism_card(
        probe_kind="leace_audit",
        precision=prec,
        status="certified" if status == "ready" else status,
        interval_lower=0.0,
        interval_upper=r2_after,
        dominant_axes=[f"post_cov={_shown(cov_after)}", f"post_r2={_shown(r2_after)}"],
        counterexample=None if status == "ready" else str(res.get("reason")),
    )
    return res


def probe_rome_patch(request: Mapping[str, Any], live: Any = None) -> Dict[str, Any]:
    """Synthesize a covariance-preconditioned ROME patch with undo & specificity checks."""
    w_raw = request.get("W")
    param_name = request.get("parameter")
    if w_raw is None and live is not None and isinstance(param_name, str) and param_name:
        w_raw = _extract_named_param_2d(live, param_name)
    if w_raw is None:
        raise ValueError("rome_propose requires `W` or a valid live `parameter`")
    w_mat = validate_matrix(w_raw, "W")
    cov_mode = str(request.get("covariance_mode") or ("preconditioned" if request.get("precondition", True) else "naive_identity"))
    res = rome_edit(
        {
            "W": w_mat,
            "K_preserve": request["K_preserve"],
            "k_star": request["k_star"],
            "v_target": request["v_target"],
            "specificity_tolerance": float(request.get("specificity_tolerance", 0.15)),
            "covariance_mode": cov_mode,
        }
    )
    if res["status"] == "ready" and "W_edited" in res:
        dw = _sub_mat(res["W_edited"], w_mat)
        res["delta_W"] = dw
        if isinstance(param_name, str) and param_name:
            res["proposed_edit"] = {"parameter": param_name, "op": "rome_delta", "shape": [len(dw), len(dw[0])]}
    drift = None if res.get("max_neighbor_drift") is None else float(res["max_neighbor_drift"])
    undo_err = None if res.get("undo_restore_error") is None else float(res["undo_restore_error"])
    status = str(res["status"])
    res["mechanism"] = _mechanism_card(
        probe_kind="rome_propose",
        precision="P1" if status == "ready" else "P3",
        status="certified" if status == "ready" else status,
        margin_to_flip=None if drift is None else max(0.0, float(request.get("specificity_tolerance", 0.15)) - drift),
        interval_lower=0.0,
        interval_upper=drift,
        dominant_axes=[f"drift={_shown(drift)}", f"undo_err={_shown(undo_err)}"],
        counterexample=None if status == "ready" else str(res.get("reason")),
    )
    return res


def probe_outlier_int8(request: Mapping[str, Any], live: Any = None) -> Dict[str, Any]:
    """Audit emergent outlier rows on a weight slice (live parameter or caller `W`)."""
    w_raw = request.get("W")
    if w_raw is None and live is not None and isinstance(request.get("parameter"), str):
        w_raw = _extract_named_param_2d(live, str(request["parameter"]))
    if w_raw is None or "X" not in request:
        raise ValueError("outlier_int8_audit requires `X` and (`W` or live `parameter`)")
    quant_mode = str(request.get("quant_mode") or (request["mode"] if request.get("mode") in {"mixed_precision", "uniform_int8"} else "mixed_precision"))
    res = llm_int8(
        {
            "X": request["X"],
            "W": w_raw,
            "mode": quant_mode,
            "outlier_threshold": float(request.get("outlier_threshold", 6.0)),
            "max_worst_row_error": float(request.get("max_worst_row_error", 0.6)),
        }
    )
    worst = None if res.get("worst_row_error") is None else float(res["worst_row_error"])
    status = str(res["status"])
    res["mechanism"] = _mechanism_card(
        probe_kind="outlier_int8_audit",
        precision="P1" if status == "ready" else "P3",
        status="certified" if status == "ready" else status,
        interval_lower=0.0,
        interval_upper=worst,
        dominant_axes=[f"outlier_cols={res.get('outlier_columns', [])}", f"worst_err={_shown(worst)}"],
        counterexample=None if status == "ready" else "argmax_mismatch_or_error_exceeded",
    )
    return res


def run_live_probe(live: Any, request: Mapping[str, Any]) -> Dict[str, Any]:
    """Dispatch any supported diagnostic/certification probe on live or caller tensors."""
    if not isinstance(request, Mapping):
        raise ValueError("probe request must be a mapping")
    mode = str(request.get("mode") or request.get("action") or "").strip()
    result: Dict[str, Any]
    if mode == "diff_certify":
        result = diff_certify(request, live=live)
    elif mode == "leace_audit":
        result = probe_leace_audit(request, live=live)
    elif mode == "rome_propose":
        result = probe_rome_patch(request, live=live)
    elif mode == "outlier_int8_audit":
        result = probe_outlier_int8(request, live=live)
    elif mode == "hybrid_margin_probe":
        cert = certify_hybrid_margin(request)
        cert["mechanism"] = _mechanism_card(
            probe_kind="hybrid_margin",
            precision=str(cert["precision"]),
            status=str(cert["status"]),
            margin_to_flip=float(cert["min_logit_margin"]),
            interval_lower=-float(cert["sound_margin_shrink_bound"]),
            interval_upper=float(cert["sound_margin_shrink_bound"]),
            dominant_axes=[f"min_gap_step={cert['min_margin_step']}", f"gap={cert['min_logit_margin']:.4g}"],
            counterexample=(
                f"step={cert['flip_witness']['step']} tok={cert['flip_witness']['base_token']}->{cert['flip_witness']['flipped_token']}"
                if cert.get("flip_witness")
                else None
            ),
        )
        result = cert
    else:
        raise ValueError(f"unsupported live_probe mode {mode!r}")

    hooks = getattr(live, "hooks", None)
    if hooks is not None and hooks.has_hooks("on_probe"):
        hooks.emit("on_probe", target=mode, output=result, state={"mechanism": result.get("mechanism")})
    return result


__all__ = [
    "FORMAT_DIFF_CERT",
    "diff_certify",
    "probe_leace_audit",
    "probe_outlier_int8",
    "probe_rome_patch",
    "run_live_probe",
]
