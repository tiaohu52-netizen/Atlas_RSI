"""Paper-calibrated diagnostic probes and Diff-Certification over live or supplied layers."""
from __future__ import annotations

from typing import Any, Dict

from atlas_runtime.live_probes import run_live_probe
from worker_contracts import specimen_done
from worker_protocol import schema_id

_REPORT_SCHEMA = schema_id("specimen_operator_report")
operation_description = "在常驻会话或调用方张量上跑论文标定的诊断探针与 Diff-Certification，给出机制卡与精度等级。"
operation_when_not = "leace_audit 要 H 与 Z，rome_propose 要 W/K_preserve/k_star/v_target，outlier_int8_audit 要 X 与 W，hybrid_margin_probe 要 prompt_tokens 与 eps，diff_certify 要 layers_before/layers_after 或 w_before/w_after；缺张量就报错。"

operation_effect = "pure"
operation_readout = False
operation_ports = {"inputs": {}, "output": _REPORT_SCHEMA}
operation_request = {"output_contract": _REPORT_SCHEMA}
operation_required = ["action"]
operation_goals = [
    "certify weight-diff and quantization output/margin bounds (Diff-Certification)",
    "run paper-calibrated LEACE, ROME, and LLM.int8 outlier probes on weights or live activations",
    "audit continuous-to-discrete hybrid rollout stability under perturbation bounds",
]
operation_port_gap = (
    "Supply `action` (`diff_certify` | `leace_audit` | `rome_propose` | `outlier_int8_audit` | `hybrid_margin_probe`)."
)
operation_modes = {
    "diff_certify": {
        "request": {"action": "diff_certify"},
        "ports": {"inputs": {}, "output": _REPORT_SCHEMA},
        "required": [],
        "effect": "pure",
        "goals": ["compute F1 affine + spectral output diff upper bound and discrete logit-gap safety margin"],
    },
    "leace_audit": {
        "request": {"action": "leace_audit"},
        "ports": {"inputs": {}, "output": _REPORT_SCHEMA},
        "required": ["H", "Z"],
        "effect": "pure",
        "goals": ["audit linear concept probe R^2 and synthesize LEACE covariance-whitened erasure projection"],
    },
    "rome_propose": {
        "request": {"action": "rome_propose"},
        "ports": {"inputs": {}, "output": _REPORT_SCHEMA},
        "required": ["W", "K_preserve", "k_star", "v_target"],
        "effect": "pure",
        "goals": ["synthesize covariance-preconditioned ROME rank-1 patch with undo & specificity verification"],
    },
    "outlier_int8_audit": {
        "request": {"action": "outlier_int8_audit"},
        "ports": {"inputs": {}, "output": _REPORT_SCHEMA},
        "required": ["X", "W"],
        "effect": "pure",
        "goals": ["audit emergent outlier column sensitivity and argmax preservation under INT8 vs mixed precision"],
    },
    "hybrid_margin_probe": {
        "request": {"action": "hybrid_margin_probe"},
        "ports": {"inputs": {}, "output": _REPORT_SCHEMA},
        "required": ["prompt_tokens", "eps"],
        "effect": "pure",
        "goals": ["probe continuous weight noise against discrete autoregressive token-flip gap"],
    },
}


def op_live_probe(worker: Any, req: Dict[str, Any]) -> Any:
    action = str(req.get("action") or req.get("mode") or "").strip()
    if action not in operation_modes:
        raise ValueError(f"unsupported live_probe action {action!r}")
    payload = run_live_probe(getattr(worker, "_live_generation", None), {**req, "mode": action})
    status = str(payload.get("status", "ready"))
    precision = str(payload.get("precision") or payload.get("mechanism", {}).get("precision") or "P1")
    return specimen_done(
        worker,
        req,
        family="live_probe",
        action=action,
        payload=payload,
        status=status,
        precision=precision,
    )
