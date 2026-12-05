"""Public Worker operation for open computation provider discovery and invocation."""

from __future__ import annotations

from typing import Any, Dict, List

from worker_contracts import specimen_done
from worker_protocol import schema_id

REPORT_SCHEMA = schema_id("specimen_operator_report")

operation_description = "发现、解析并调用开放计算提供者：inventory 列清单，resolve 解析唯一兼容提供者，invoke 按能力调用并带回出处。"
operation_when_not = "解析不到提供者时结果是 needs_backend 而不是失败结论，调用按 fail-closed 语义返回；请求字段超出白名单直接报错；它不碰模型。"

operation_effect = "pure"
operation_readout = False
operation_ports = {"inputs": {}, "output": REPORT_SCHEMA}
operation_request = {"output_contract": REPORT_SCHEMA}
operation_required = ["action"]
operation_goals = [
    "discover open computation providers across nonlinear, unstructured, and structural families",
    "resolve one provider fail-closed and invoke it with provenance and explicit failure status",
]
operation_modes = {
    "inventory": {
        "request": {"action": "inventory"},
        "ports": {"inputs": {}, "output": REPORT_SCHEMA},
        "required": ["action"],
        "effect": "pure",
        "goals": ["list declared and unavailable open computation providers"],
    },
    "resolve": {
        "request": {"action": "resolve"},
        "ports": {"inputs": {}, "output": REPORT_SCHEMA},
        "required": ["action", "capability"],
        "effect": "pure",
        "goals": ["resolve exactly one version-compatible provider for a capability"],
    },
    "invoke": {
        "request": {"action": "invoke"},
        "ports": {"inputs": {}, "output": REPORT_SCHEMA},
        "required": ["action", "request"],
        "effect": "pure",
        "goals": ["invoke a declared computation capability with fail-closed result semantics"],
    },
}

_COMMON_KEYS = {
    "op",
    "version",
    "interface",
    "operation",
    "channel",
    "evidence_refs",
    "caliber_ref",
    "provenance_ref",
    "output_contract",
    "action",
    "capability",
    "family",
    "provider_version",
    "request",
    "persist_to_store",
}


def op_open_compute(worker: Any, req: Dict[str, Any]) -> List[Dict[str, Any]]:
    from atlas_runtime.compute_providers import (
        ComputeRequest,
        inventory,
        resolve,
        invoke,
    )

    extra = set(req) - _COMMON_KEYS
    if extra:
        raise ValueError(f"unsupported open_compute fields: {sorted(extra)}")
    action = str(req.get("action") or "")
    if action not in operation_modes:
        raise ValueError(f"unsupported open_compute action {action!r}")

    if action == "inventory":
        payload = {
            "status": "ready",
            "providers": inventory(),
            "families": ["nonlinear", "unstructured", "structural"],
            "evidence": {"level": "P2", "instrument": "atlas.compute_providers.inventory"},
        }
        return specimen_done(worker, req, family="open_compute", action=action,
                             payload=payload, status="ready", precision="P2")

    if action == "resolve":
        capability = str(req.get("capability") or "")
        if not capability:
            raise ValueError("resolve requires a nonempty capability")
        resolution = resolve(
            capability,
            version=str(req.get("provider_version") or "1.0"),
            family=req.get("family"),
        )
        payload = {
            "status": "ready" if resolution.status == "resolved" else "needs_backend",
            "resolution": resolution.status,
            "candidates": list(resolution.candidates),
            "reason": resolution.reason,
            "manifest": resolution.provider.manifest.to_dict() if resolution.provider else None,
            "evidence": {"level": "P2", "instrument": "atlas.compute_providers.resolve"},
        }
        return specimen_done(worker, req, family="open_compute", action=action,
                             payload=payload, status=payload["status"], precision="P2")

    raw = req.get("request")
    if not isinstance(raw, dict):
        raise ValueError("invoke requires a request object")
    request = ComputeRequest(
        id=str(raw.get("id") or ""),
        capability=str(raw.get("capability") or ""),
        inputs=dict(raw.get("inputs") or {}),
        params=dict(raw.get("params") or {}),
        provenance=dict(raw.get("provenance") or {}),
    )
    result = invoke(
        request,
        version=str(req.get("provider_version") or "1.0"),
        family=req.get("family"),
    )
    payload = {
        "status": result.status,
        "result": result.to_dict(),
        "evidence": {
            "level": result.evidence_level,
            "instrument": result.provider_id,
            "provenance": result.provenance,
        },
    }
    return specimen_done(worker, req, family="open_compute", action=action,
                         payload=payload, status=result.status,
                         precision=result.evidence_level)
