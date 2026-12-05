"""Continuous nonlinear DAG capture, affine certification, and regional operator Worker.

Promotes the D1-D4 continuous equivalence laboratory into a first-class typed
Atlas Worker operation (`atlas.continuous_equivalence_report/1`) connected to
`AtlasContext` (content-addressed `Store` persistence + `ArtifactRef` emission).
"""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Tuple

from worker_contracts import typed_output
from worker_protocol import schema_id

REPORT_SCHEMA = schema_id("continuous_equivalence_report")

operation_description = "对连续标本做精确有理与区间算术：捕获计算 DAG、认证盒内条件、区域体积与逐区敏感性区间。"
operation_when_not = "它只对连续标本文件有效，普通权重模型走 forward/attention 那套；认证不成立时只回 undetermined；它不做前向、不占 GPU。"

operation_effect = "pure"
operation_readout = False
operation_ports = {"inputs": {}, "output": REPORT_SCHEMA}
operation_request = {"output_contract": REPORT_SCHEMA}
operation_required = ["action", "artifact_path", "tokens", "shadow"]
operation_goals = [
    "capture hash-consed exact continuous DAGs and verify against reference forward",
    "certify affine arithmetic enclosures, adaptive region volumes, and regional sensitivity intervals (P1/P2)",
]
operation_modes = {
    "capture_forward": {
        "request": {"action": "capture_forward"},
        "ports": {"inputs": {}, "output": REPORT_SCHEMA},
        "required": ["artifact_path", "tokens", "shadow"],
        "effect": "pure",
        "goals": ["capture dual exact computation DAG for a continuous artifact"],
    },
    "evaluate_box": {
        "request": {"action": "evaluate_box"},
        "ports": {"inputs": {}, "output": REPORT_SCHEMA},
        "required": ["artifact_path", "tokens", "shadow", "box"],
        "effect": "pure",
        "goals": ["certify affine arithmetic region conditions on a continuous knob box"],
    },
    "certify_region": {
        "request": {"action": "certify_region"},
        "ports": {"inputs": {}, "output": REPORT_SCHEMA},
        "required": ["artifact_path", "tokens", "shadow", "box"],
        "effect": "pure",
        "goals": ["adaptively certify volume fraction and boundary candidates on a knob box"],
    },
    "regional_attribution": {
        "request": {"action": "regional_attribution"},
        "ports": {"inputs": {}, "output": REPORT_SCHEMA},
        "required": ["artifact_path", "tokens", "shadow", "regions", "position", "output_index"],
        "effect": "pure",
        "goals": ["compute per-region certified sensitivity intervals and structural branch agreement"],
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
    "artifact_path",
    "tokens",
    "shadow",
    "box",
    "regions",
    "position",
    "output_index",
    "dps",
    "max_depth",
    "persist_to_store",
}


def _fraction(value: Any) -> Fraction:
    if isinstance(value, (int, float, str)):
        return Fraction(str(value)) if isinstance(value, str) else Fraction(value)
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return Fraction(int(value[0]), int(value[1]))
    raise ValueError(f"cannot parse exact rational coordinate from {value!r}")


def _box(raw: Any) -> List[Tuple[Fraction, Fraction]]:
    if not isinstance(raw, list) or not raw:
        raise ValueError("box must be a nonempty list of [lo, hi] pairs")
    return [(_fraction(lo), _fraction(hi)) for lo, hi in raw]


def _resolve_artifact(worker: Any, spec: str) -> Path:
    text = str(spec or "").strip()
    if not text:
        raise ValueError("artifact_path must be nonempty")
    path = Path(text)
    if path.is_file():
        return path
    raise FileNotFoundError(f"continuous specimen artifact not found: {text}")


def op_continuous_equivalence(worker: Any, req: Dict[str, Any]) -> List[Dict[str, Any]]:
    extra = set(req) - _COMMON_KEYS
    if extra:
        raise ValueError(f"unsupported continuous_equivalence fields: {sorted(extra)}")
    action = str(req.get("action") or "")
    if action not in operation_modes:
        raise ValueError(f"unsupported continuous_equivalence action {action!r}")

    from atlas_runtime.specimens.continuous.exact_graph import (
        Capture,
        capture_symbolic,
        certify_region_adaptive,
        evaluate_box_conditions_affine,
        forward,
    )
    from atlas_runtime.specimens.continuous.regional_operators import regional_attribution

    artifact = _resolve_artifact(worker, req["artifact_path"])
    tokens = [int(t) for t in req["tokens"]]
    shadow = tuple(_fraction(v) for v in req["shadow"])
    dps = int(req.get("dps", 20))

    from mpmath import iv, mp

    prev_mp_dps = mp.dps
    prev_iv_dps = iv.dps
    try:
        cap = Capture(artifact)

        if action == "capture_forward":
            knobs = [cap.symbolic(f"k{i}", v) for i, v in enumerate(shadow)]
            logits = forward(cap, tokens, knobs)
            report: Dict[str, Any] = {
                "schema": REPORT_SCHEMA,
                "action": action,
                "status": "ready",
                "precision": "P1",
                "provenance": {"artifact": str(artifact), "tokens": tokens},
                "dag_nodes": len(cap.dag.nodes),
                "positions": len(logits),
                "vocab_size": len(logits[0]) if logits else 0,
            }
        elif action == "evaluate_box":
            box = _box(req["box"])
            trace, knobs = capture_symbolic(cap, tokens, shadow)
            cert = evaluate_box_conditions_affine(cap, trace, knobs, box, dps=dps)
            certified = bool(cert.get("certified"))
            report = {
                "schema": REPORT_SCHEMA,
                "action": action,
                "status": "certified" if certified else "undetermined",
                "precision": "P1",
                "provenance": {"artifact": str(artifact), "tokens": tokens, "dps": dps},
                **cert,
            }
        elif action == "certify_region":
            box = _box(req["box"])
            max_depth = int(req.get("max_depth", 4))
            cert = certify_region_adaptive(cap, tokens, shadow, box, max_depth=max_depth, dps=dps)
            report = {
                "schema": REPORT_SCHEMA,
                "action": action,
                "status": "certified" if cert.get("certified_volume_fraction") is not None and cert["certified_volume_fraction"] > 0 else "undetermined",
                "precision": "P1",
                "provenance": {"artifact": str(artifact), "tokens": tokens, "dps": dps},
                **cert,
            }
        else:
            regions_raw = req["regions"]
            regions = []
            for spec in regions_raw:
                if isinstance(spec, dict):
                    regions.append((_box(spec["box"]), tuple(_fraction(v) for v in spec["shadow"])))
                else:
                    regions.append(_box(spec))
            position = int(req["position"])
            output_index = int(req["output_index"])
            attr = regional_attribution(cap, tokens, shadow, regions, position, output_index, dps=dps)
            report = {
                "schema": REPORT_SCHEMA,
                "action": action,
                "status": "certified" if attr["regions_certified"] == attr["regions_queried"] else "undetermined",
                "precision": "P1",
                "provenance": {"artifact": str(artifact), "tokens": tokens, "dps": dps},
                **attr,
            }
    finally:
        mp.dps = prev_mp_dps
        iv.dps = prev_iv_dps

    if req.get("persist_to_store") and worker is not None:
        ctx = worker.atlas_context()
        report["artifact_ref"] = ctx.artifact_ref(
            schema=REPORT_SCHEMA,
            kind="continuous_equivalence_report",
            level="L2",
            precision=report["precision"],
            value=report,
        )

    out = typed_output(req, report, REPORT_SCHEMA) if "output_contract" in req else {
        "schema": REPORT_SCHEMA,
        "value": report,
    }
    return [{"done": {"output": out, "device": "cpu", "n_forward": 0}}]
