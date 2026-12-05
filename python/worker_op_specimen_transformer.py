"""Unified end-to-end Micro Transformer hybrid specimen Worker operation.

Exposes continuous-weights x discrete-autoregressive-loop rollouts, margin-to-flip
hybrid certification, Top-k Vector MoE routing audits, 4-stage lifecycle tracking,
and Zipf power-law distribution surface probes under `worker.specimen_transformer`.
"""
from __future__ import annotations

from typing import Any, Dict

from atlas_runtime.specimens.transformer_hybrid import (
    certify_hybrid_margin,
    four_axis_response_study,
    lifecycle_study,
    moe_route_audit,
    rollout,
    zipf_surface_probe,
)
from worker_contracts import specimen_done
from worker_protocol import schema_id

_REPORT_SCHEMA = schema_id("specimen_operator_report")
operation_description = "在统一的 Micro Transformer 虚构样本上做端到端实验：RoPE 与 KV 缓存的自回归 rollout、连续权重扰动的翻牌裕度认证、Top-k 向量 MoE 路由审计、四阶段生命周期追踪和 Zipf 尾部探针。"
operation_when_not = "只对那个虚构的 Micro Transformer 有效，不是一般模型的探针；每个动作要各自的参数（rollout 要 prompt_tokens，hybrid_certify 还要 eps），参数不全直接报错；训练与生命周期都发生在虚构样本里，不碰真实权重。"

operation_effect = "pure"
operation_readout = False
operation_ports = {"inputs": {}, "output": _REPORT_SCHEMA}
operation_request = {"output_contract": _REPORT_SCHEMA}
operation_required = ["action"]
operation_goals = [
    "run causal RoPE/KV-cache autoregressive rollout on the unified Micro Transformer specimen",
    "certify hybrid continuous-weight perturbation margin-to-flip across discrete autoregressive tokens",
    "audit Top-k vector MoE load balance, same-specimen lifecycle evolution, and Zipf token tails",
]
operation_port_gap = "Supply `action` (`rollout` | `hybrid_certify` | `moe_route` | `lifecycle` | `zipf_probe`)."
operation_modes = {
    "rollout": {
        "request": {"action": "rollout"},
        "ports": {"inputs": {}, "output": _REPORT_SCHEMA},
        "required": ["prompt_tokens"],
        "effect": "pure",
        "goals": ["run full RoPE + RMSNorm + KV-cache autoregressive rollout and verify KV parity"],
    },
    "hybrid_certify": {
        "request": {"action": "hybrid_certify"},
        "ports": {"inputs": {}, "output": _REPORT_SCHEMA},
        "required": ["prompt_tokens", "eps"],
        "effect": "pure",
        "goals": ["certify P1 margin-to-flip or produce P0 concrete token-flip counterexample"],
    },
    "moe_route": {
        "request": {"action": "moe_route"},
        "ports": {"inputs": {}, "output": _REPORT_SCHEMA},
        "required": [],
        "effect": "pure",
        "goals": ["audit Top-k vector MoE expert routing balance, gate margin, and capacity drops"],
    },
    "lifecycle": {
        "request": {"action": "lifecycle"},
        "ports": {"inputs": {}, "output": _REPORT_SCHEMA},
        "required": [],
        "effect": "pure",
        "goals": ["track one Micro Transformer specimen through pretrain, SFT, DPO alignment, and INT8"],
    },
    "zipf_probe": {
        "request": {"action": "zipf_probe"},
        "ports": {"inputs": {}, "output": _REPORT_SCHEMA},
        "required": [],
        "effect": "pure",
        "goals": ["compare heavy-tailed Zipf distributions against uniform streams on the same Transformer"],
    },
    "four_axis": {
        "request": {"action": "four_axis"},
        "ports": {"inputs": {}, "output": _REPORT_SCHEMA},
        "required": [],
        "effect": "pure",
        "goals": ["produce paired comparable corpus/task/training/internal_change responses on the fictional specimen"],
    },
}

_HANDLERS = {
    "rollout": rollout,
    "hybrid_certify": certify_hybrid_margin,
    "moe_route": moe_route_audit,
    "lifecycle": lifecycle_study,
    "zipf_probe": zipf_surface_probe,
    "four_axis": lambda req: four_axis_response_study(int(req.get("seed", 42))),
}


def op_specimen_transformer(worker: Any, req: Dict[str, Any]) -> Any:
    action = str(req.get("action") or "").strip()
    handler = _HANDLERS.get(action)
    if handler is None:
        raise ValueError(f"unsupported specimen_transformer action {action!r}")
    payload = handler(req)
    status = str(payload.get("status", "ready"))
    precision = str(payload.get("precision", "P1"))
    return specimen_done(
        worker,
        req,
        family="transformer_hybrid",
        action=action,
        payload=payload,
        status=status,
        precision=precision,
    )
