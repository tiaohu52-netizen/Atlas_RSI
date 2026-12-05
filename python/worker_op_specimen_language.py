"""Gröbner quotient measurement languages, subset-minimality, k-way attribution, and epistemic gating.

Exposes `continuous_language`, `minimal_language`, `interactions`, and `evidence_levels`
as a first-class, planner-eligible pure Worker operation.
"""

from __future__ import annotations

from fractions import Fraction

from atlas_runtime.specimens.continuous_language import (
    boolean_ideal,
    independent_intrinsic,
    measurement_language,
)
from atlas_runtime.specimens.evidence_levels import (
    LevelConfusion,
    convict,
    propose,
    restate_undecided,
    tag,
)
from atlas_runtime.specimens.interactions import attribute_interaction
from atlas_runtime.specimens.minimal_language import minimal_language
from atlas_runtime.specimens.operators import _limits, _surface
from atlas_runtime.specimens.oracle import initial_table
from atlas_runtime.specimens.polynomial import BudgetExceeded, Ideal, Ring
from atlas_runtime.specimens.polynomial_operators import _limits as _poly_limits
from worker_contracts import specimen_done
from worker_protocol import schema_id

_REPORT_SCHEMA = schema_id("specimen_operator_report")
operation_description = "在多项式环与理想上算商环下的最小测量语言、Rabinowitsch 意义下的内在变量独立、k 路交互的参与者归因，并按 P0-P4 分层强制认识论结论。"
operation_when_not = "只对虚构的多项式与布尔理想样本有效；预算超限回 SpecimenLanguageBudgetExceeded、跨层引用低层证据回 EpistemicLevelConfusion，都是失败闭的；Groebner 环的极限有限，变量一多就顶到上限。"

operation_effect = "pure"
operation_readout = False
operation_ports = {"inputs": {}, "output": _REPORT_SCHEMA}
operation_request = {"output_contract": _REPORT_SCHEMA}
operation_required = ["action"]
operation_goals = [
    "compute quotient-ring minimal measurement languages and intrinsic Rabinowitsch variable independence",
    "attribute exact k-way higher-order interactions and enforce fail-closed P0-P4 epistemic strata",
]
operation_port_gap = "Supply `action` and a polynomial ring/ideal, surface interaction group, or leveled evidence claim."
operation_modes = {
    "quotient_language": {
        "request": {"action": "quotient_language"},
        "ports": {"inputs": {}, "output": _REPORT_SCHEMA},
        "required": ["variables", "questions"],
        "effect": "pure",
        "goals": ["compute normal-form quotient measurement language over continuous/boolean constraint ideals"],
    },
    "minimal_language": {
        "request": {"action": "minimal_language"},
        "ports": {"inputs": {}, "output": _REPORT_SCHEMA},
        "required": ["variables", "question"],
        "effect": "pure",
        "goals": ["find all smallest coordinate subsets factoring a question modulo ideal I"],
    },
    "intrinsic_independence": {
        "request": {"action": "intrinsic_independence"},
        "ports": {"inputs": {}, "output": _REPORT_SCHEMA},
        "required": ["variables", "question", "var_index"],
        "effect": "pure",
        "goals": ["decide exact function-level variable independence on V(I) via Rabinowitsch trick"],
    },
    "attribute_interaction": {
        "request": {"action": "attribute_interaction"},
        "ports": {"inputs": {}, "output": _REPORT_SCHEMA},
        "required": ["source", "group"],
        "effect": "pure",
        "goals": ["attribute exact k-way interaction participants by independent elimination"],
    },
    "epistemic_certify": {
        "request": {"action": "epistemic_certify"},
        "ports": {"inputs": {}, "output": _REPORT_SCHEMA},
        "required": ["evidence"],
        "effect": "pure",
        "goals": ["enforce P0-P4 precision-strata separation and reject level confusion fail-closed"],
    },
}

_COMMON_KEYS = {
    "op", "version", "interface", "operation", "channel", "evidence_refs",
    "caliber_ref", "provenance_ref", "output_contract", "persist_to_store", "action",
}


def _parse_poly(terms, n_vars):
    if not isinstance(terms, list):
        raise ValueError("polynomial must be a list of {'powers': [...], 'value': ...}")
    poly = {}
    for entry in terms:
        if not isinstance(entry, dict) or set(entry) != {"powers", "value"}:
            raise ValueError("each polynomial term must have exact keys {'powers', 'value'}")
        powers = entry["powers"]
        if not isinstance(powers, list) or len(powers) != n_vars or any(type(p) is not int or p < 0 for p in powers):
            raise ValueError(f"powers must be a length-{n_vars} list of nonnegative integers")
        mono = tuple(powers)
        val = Fraction(str(entry["value"]))
        if val:
            poly[mono] = poly.get(mono, Fraction(0)) + val
            if not poly[mono]:
                del poly[mono]
    return poly


def _build_ring_and_ideal(req):
    variables = tuple(req["variables"])
    if not variables or len(set(variables)) != len(variables):
        raise ValueError("variables must be distinct non-empty names")
    limits = _poly_limits(req.get("limits") or {})
    ring = Ring(variables, limits)
    n_vars = len(variables)
    constraints = []
    if req.get("boolean"):
        constraints.extend(boolean_ideal(ring).constraints)
    for raw in req.get("constraints", []):
        constraints.append(_parse_poly(raw, n_vars))
    ideal = Ideal(ring, constraints)
    return ring, ideal, constraints


def op_specimen_language(worker, req):
    if worker is not None:
        worker.exit_code = 0
    action = req.get("action")
    if not action or not isinstance(action, str):
        raise ValueError("missing required field: action")

    try:
        if action == "quotient_language":
            allowed = _COMMON_KEYS | {"variables", "constraints", "boolean", "questions", "limits"}
            if set(req) - allowed:
                raise ValueError(f"unsupported fields: {sorted(set(req) - allowed)}")
            for k in ("variables", "questions"):
                if k not in req:
                    raise ValueError(f"missing required field: {k}")
            ring, ideal, _ = _build_ring_and_ideal(req)
            questions = {name: _parse_poly(terms, len(ring.variables)) for name, terms in req["questions"].items()}
            result = measurement_language(ring, ideal, questions)
            payload = {"action": action, "language": result, "evidence": tag("P0", {"size": result["language_size"]}, "specimen_language:quotient_language")}

        elif action == "minimal_language":
            allowed = _COMMON_KEYS | {"variables", "constraints", "boolean", "question", "limits", "max_subset_size"}
            if set(req) - allowed:
                raise ValueError(f"unsupported fields: {sorted(set(req) - allowed)}")
            for k in ("variables", "question"):
                if k not in req:
                    raise ValueError(f"missing required field: {k}")
            ring, ideal, _ = _build_ring_and_ideal(req)
            poly = _parse_poly(req["question"], len(ring.variables))
            result = minimal_language(ring, ideal, poly, extra_limits=req.get("limits"), max_subset_size=req.get("max_subset_size"))
            payload = {"action": action, "minimal": result, "evidence": tag("P0", {"minimal_size": result.get("minimal_size")}, "specimen_language:minimal_language")}

        elif action == "intrinsic_independence":
            allowed = _COMMON_KEYS | {"variables", "constraints", "boolean", "question", "var_index", "limits"}
            if set(req) - allowed:
                raise ValueError(f"unsupported fields: {sorted(set(req) - allowed)}")
            for k in ("variables", "question", "var_index"):
                if k not in req:
                    raise ValueError(f"missing required field: {k}")
            ring, _, constraints = _build_ring_and_ideal(req)
            var_index = int(req["var_index"])
            if not 0 <= var_index < len(ring.variables):
                raise ValueError(f"var_index out of range: {var_index}")
            poly = _parse_poly(req["question"], len(ring.variables))
            result = independent_intrinsic(ring, constraints, poly, var_index, extra_limits=req.get("limits"))
            payload = {"action": action, "independence": result, "evidence": tag("P0", {"independent": result["independent"]}, "specimen_language:intrinsic_independence")}

        elif action == "attribute_interaction":
            allowed = _COMMON_KEYS | {"source", "group", "tolerance", "limits"}
            if set(req) - allowed:
                raise ValueError(f"unsupported fields: {sorted(set(req) - allowed)}")
            for k in ("source", "group"):
                if k not in req:
                    raise ValueError(f"missing required field: {k}")
            surface = _surface(req["source"], _limits(req.get("limits") or {}))
            table = initial_table(surface)
            axis_idx = {name: i for i, name in enumerate(surface.axes)}
            for name in req["group"]:
                if name not in axis_idx:
                    raise ValueError(f"unknown axis in group: {name!r}")

            def observe(names):
                mask = sum(1 << axis_idx[name] for name in names)
                return tuple(float(v) for v in table[mask])

            base = tuple(float(v) for v in table[0])
            tolerance = float(req.get("tolerance", 1e-9))
            participants, report = attribute_interaction(surface, tuple(req["group"]), base, tolerance, observe)
            payload = {
                "action": action,
                "participants": list(participants) if participants is not None else None,
                "report": report,
                "evidence": tag("P0", {"status": report["status"]}, "specimen_language:attribute_interaction"),
            }

        elif action == "epistemic_certify":
            allowed = _COMMON_KEYS | {"evidence", "claim_level", "context", "role", "certification_report"}
            if set(req) - allowed:
                raise ValueError(f"unsupported fields: {sorted(set(req) - allowed)}")
            if "evidence" not in req:
                raise ValueError("missing required field: evidence")
            ev = req["evidence"]
            role = req.get("role", "convict")
            context = req.get("context", "specimen_language")
            if role == "propose":
                verdict = propose(ev, context)
            elif role == "convict":
                if "claim_level" not in req:
                    raise ValueError("convict role requires claim_level")
                verdict = convict(ev, req["claim_level"], context)
            else:
                raise ValueError(f"unknown epistemic role: {role!r}")
            extra_restate = restate_undecided(req["certification_report"]) if "certification_report" in req else None
            payload = {"action": action, "verdict": verdict, "restated_certification": extra_restate}

        else:
            raise ValueError(f"unknown specimen_language action: {action!r}")

    except BudgetExceeded as exc:
        if worker is not None:
            worker.exit_code = 1
        return [{"error": {
            "type": "SpecimenLanguageBudgetExceeded",
            "message": str(exc),
            "where": "specimen_language",
            "hint": "Increase Gröbner ring limits or narrow variable count.",
            "budget": exc.details,
        }}]
    except LevelConfusion as exc:
        if worker is not None:
            worker.exit_code = 1
        return [{"error": {
            "type": "EpistemicLevelConfusion",
            "message": str(exc),
            "where": "specimen_language",
            "hint": "Do not cite P3/P4 or lower-stratum evidence for higher-stratum theorem claims.",
            "details": exc.details,
        }}]

    return specimen_done(worker, req, family="language", action=action, payload=payload)


def hint_of(req):
    return (
        "Choose action in {quotient_language, minimal_language, intrinsic_independence, "
        "attribute_interaction, epistemic_certify} for quotient-ring measurement languages and P0-P4 epistemic certification."
    )
