"""Exact rational specimen bridges, revision carry-over, and nonlinear decidability islands.

Connects `bridge`, `provenance`, `revision`, `monomial_lift` -> `linear_equivalence.compare`,
and `pwl_island` into a unified, planner-eligible pure Worker operation.
"""

from __future__ import annotations

from fractions import Fraction

from atlas_runtime.linear_equivalence import compare as linear_compare
from atlas_runtime.specimens.bridge import (
    measured_values,
    to_multilinear,
    to_parametric,
    training_certificate,
)
from atlas_runtime.specimens.evidence_levels import tag
from atlas_runtime.specimens.idempotency import (
    check_bridge_roundtrip_identity,
    classify_edit_operator_idempotency,
)
from atlas_runtime.specimens.monomial_lift import (
    lift_initial,
    lift_readout,
    lift_transition,
    wire_matrix,
    wire_vector,
)
from atlas_runtime.specimens.provenance import attach as attach_provenance
from atlas_runtime.specimens.provenance import revision_path, validate as validate_provenance
from atlas_runtime.specimens.pwl_island import (
    PiecewiseLinearSystem,
    bounded_equivalence,
    region_divergence,
)
from atlas_runtime.specimens.revision import execute_revision
from worker_contracts import specimen_done
from worker_protocol import schema_id

_REPORT_SCHEMA = schema_id("specimen_operator_report")
operation_description = "精确有理样本桥接、修订继承与非线性可判定性孤岛。"
operation_when_not = "只对符号样本有效；真实权重模型用 forward/attention 系列操作。"

operation_effect = "pure"
operation_readout = False
operation_ports = {"inputs": {}, "output": _REPORT_SCHEMA}
operation_request = {"output_contract": _REPORT_SCHEMA}
operation_required = ["action"]
operation_goals = [
    "convert multilinear and parametric specimens bidirectionally with exact rational certificates",
    "compute exact affine symbolic training certificates and revision carry-over on specimens",
    "decide monomial-lifted polynomial-readout equivalence via linear_equivalence and bounded PWL equivalence",
]
operation_port_gap = "Supply `action` and the corresponding typed specimen payload."
operation_modes = {
    "to_parametric": {
        "request": {"action": "to_parametric"},
        "ports": {"inputs": {}, "output": _REPORT_SCHEMA},
        "required": ["specimen"],
        "effect": "pure",
        "goals": ["lift multilinear corner specimen to parametric polynomial family and measured values"],
    },
    "to_multilinear": {
        "request": {"action": "to_multilinear"},
        "ports": {"inputs": {}, "output": _REPORT_SCHEMA},
        "required": ["declaration", "values"],
        "effect": "pure",
        "goals": ["materialize parametric specimen into multilinear corner form without forward pass"],
    },
    "training_certificate": {
        "request": {"action": "training_certificate"},
        "ports": {"inputs": {}, "output": _REPORT_SCHEMA},
        "required": ["specimen", "train"],
        "effect": "pure",
        "goals": ["derive exact affine symbolic gradient certificate c' = M*c + b"],
    },
    "execute_revision": {
        "request": {"action": "execute_revision"},
        "ports": {"inputs": {}, "output": _REPORT_SCHEMA},
        "required": ["declaration", "new_revision", "new_parameter_values"],
        "effect": "pure",
        "goals": ["perform exact revision-invariant parameter carry-over or fail-closed refit refusal"],
    },
    "monomial_lift_equivalence": {
        "request": {"action": "monomial_lift_equivalence"},
        "ports": {"inputs": {}, "output": _REPORT_SCHEMA},
        "required": ["left", "right"],
        "effect": "pure",
        "goals": ["decide exact equivalence of linear transitions + polynomial readouts via monomial lifting"],
    },
    "pwl_bounded_equivalence": {
        "request": {"action": "pwl_bounded_equivalence"},
        "ports": {"inputs": {}, "output": _REPORT_SCHEMA},
        "required": ["left", "right", "alphabet", "horizon"],
        "effect": "pure",
        "goals": ["decide exact horizon-bounded equivalence and region divergence for piecewise-linear systems"],
    },
    "idempotency_certificate": {
        "request": {"action": "idempotency_certificate"},
        "ports": {"inputs": {}, "output": _REPORT_SCHEMA},
        "required": ["specimen"],
        "effect": "pure",
        "goals": ["verify P0 bridge round-trip identity and classify edit operator idempotency with exact rational witnesses"],
    },
}

_COMMON_KEYS = {
    "op", "version", "interface", "operation", "channel", "evidence_refs",
    "caliber_ref", "provenance_ref", "output_contract", "persist_to_store", "action",
}


def _check_keys(req, specific):
    extra = set(req) - (_COMMON_KEYS | specific)
    if extra:
        raise ValueError(f"unsupported specimen_bridge fields: {sorted(extra)}")
    missing = [k for k in sorted(specific) if k in _REQUIRED_MARKERS and k not in req]
    return missing


_REQUIRED_MARKERS = set()


def _parse_poly_terms(terms, dim):
    if not isinstance(terms, list):
        raise ValueError("polynomial readout terms must be a list of {'powers': [...], 'value': ...}")
    out = {}
    for item in terms:
        if not isinstance(item, dict) or set(item) != {"powers", "value"}:
            raise ValueError("each polynomial term must have exact keys {'powers', 'value'}")
        powers = item["powers"]
        if not isinstance(powers, list) or len(powers) != dim or any(type(p) is not int or p < 0 for p in powers):
            raise ValueError(f"term powers must be a length-{dim} list of nonnegative ints")
        mono = tuple(powers)
        out[mono] = out.get(mono, Fraction(0)) + Fraction(str(item["value"]))
    return out


def _lift_system(spec):
    required = {"dim", "degree", "initial", "transitions", "readout"}
    missing = required - set(spec)
    if missing:
        raise ValueError(f"monomial-lift system missing fields: {sorted(missing)}")
    dim = int(spec["dim"])
    degree = int(spec["degree"])
    if dim <= 0 or degree < 0:
        raise ValueError("dim must be positive and degree must be nonnegative")
    lifted_init = {
        name: wire_vector(lift_initial([Fraction(str(v)) for v in vec], dim, degree))
        for name, vec in spec["initial"].items()
    }
    lifted_trans = {
        act: wire_matrix(lift_transition([[Fraction(str(v)) for v in row] for row in mat], dim, degree))
        for act, mat in spec["transitions"].items()
    }
    lifted_readout = {
        name: wire_vector(lift_readout(_parse_poly_terms(terms, dim), dim, degree))
        for name, terms in spec["readout"].items()
    }
    return {"initial": lifted_init, "transitions": lifted_trans, "readout": lifted_readout}


def _pwl_system(spec):
    required = {"dim", "guard", "threshold", "branches", "readout", "initial"}
    missing = required - set(spec)
    if missing:
        raise ValueError(f"piecewise-linear system missing fields: {sorted(missing)}")
    return PiecewiseLinearSystem(
        dim=int(spec["dim"]),
        guard=[Fraction(str(v)) for v in spec["guard"]],
        threshold=Fraction(str(spec["threshold"])),
        branches=[[[Fraction(str(v)) for v in row] for row in branch] for branch in spec["branches"]],
        readout=[Fraction(str(v)) for v in spec["readout"]],
        initial=[Fraction(str(v)) for v in spec["initial"]],
    )


def _wire_fraction(value):
    return str(value) if isinstance(value, Fraction) else value


def _serialize_pwl(obj):
    if isinstance(obj, Fraction):
        return str(obj)
    if isinstance(obj, dict):
        return {k: _serialize_pwl(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_serialize_pwl(v) for v in obj]
    return obj


def op_specimen_bridge(worker, req):
    if worker is not None:
        worker.exit_code = 0
    action = req.get("action")
    if not action or not isinstance(action, str):
        raise ValueError("missing required field: action")

    if action == "to_parametric":
        allowed = _COMMON_KEYS | {"specimen", "provenance"}
        extra = set(req) - allowed
        if extra:
            raise ValueError(f"unsupported specimen_bridge fields: {sorted(extra)}")
        if "specimen" not in req:
            raise ValueError("missing required field: specimen")
        declaration = to_parametric(req["specimen"])
        if "provenance" in req and req["provenance"] is not None:
            prov = req["provenance"]
            declaration = attach_provenance(
                declaration,
                prov["source_id"],
                prov["source_revision"],
                prov["transformation"],
                equivalence_language=prov.get("equivalence_language"),
            )
            validate_provenance(declaration)
        values = {k: str(v) for k, v in measured_values(req["specimen"]).items()}
        payload = {
            "action": action,
            "declaration": declaration,
            "values": values,
            "evidence": tag("P0", {"parameters": len(values)}, "specimen_bridge:to_parametric"),
        }

    elif action == "to_multilinear":
        allowed = _COMMON_KEYS | {"declaration", "values"}
        extra = set(req) - allowed
        if extra:
            raise ValueError(f"unsupported specimen_bridge fields: {sorted(extra)}")
        for k in ("declaration", "values"):
            if k not in req:
                raise ValueError(f"missing required field: {k}")
        values = {k: Fraction(str(v)) for k, v in req["values"].items()}
        specimen = to_multilinear(req["declaration"], values)
        payload = {
            "action": action,
            "specimen": specimen,
            "evidence": tag("P0", {"terms": len(specimen["terms"])}, "specimen_bridge:to_multilinear"),
        }

    elif action == "training_certificate":
        allowed = _COMMON_KEYS | {"specimen", "train", "steps"}
        extra = set(req) - allowed
        if extra:
            raise ValueError(f"unsupported specimen_bridge fields: {sorted(extra)}")
        for k in ("specimen", "train"):
            if k not in req:
                raise ValueError(f"missing required field: {k}")
        steps = int(req.get("steps", 1))
        if steps <= 0:
            raise ValueError("steps must be positive")
        cert = training_certificate(req["specimen"], req["train"], steps=steps)
        payload = {
            "action": action,
            "certificate": cert,
            "evidence": tag("P0", {"rows": len(cert["rows"]), "steps": steps}, "specimen_bridge:training_certificate"),
        }

    elif action == "execute_revision":
        allowed = _COMMON_KEYS | {"declaration", "new_revision", "new_parameter_values"}
        extra = set(req) - allowed
        if extra:
            raise ValueError(f"unsupported specimen_bridge fields: {sorted(extra)}")
        for k in ("declaration", "new_revision", "new_parameter_values"):
            if k not in req:
                raise ValueError(f"missing required field: {k}")
        rev = execute_revision(req["declaration"], req["new_revision"], req["new_parameter_values"])
        level = "P0" if rev["status"] == "carried-over" else "P4"
        payload = {
            "action": action,
            "revision": rev,
            "path_check": revision_path(req["declaration"], req["new_revision"]),
            "evidence": tag(level, {"status": rev["status"]}, "specimen_bridge:execute_revision"),
        }

    elif action == "monomial_lift_equivalence":
        allowed = _COMMON_KEYS | {"left", "right", "probes", "max_basis"}
        extra = set(req) - allowed
        if extra:
            raise ValueError(f"unsupported specimen_bridge fields: {sorted(extra)}")
        for k in ("left", "right"):
            if k not in req:
                raise ValueError(f"missing required field: {k}")
        lifted_left = _lift_system(req["left"])
        lifted_right = _lift_system(req["right"])
        comparison = linear_compare(
            lifted_left,
            lifted_right,
            probes=req.get("probes", ()),
            max_basis=req.get("max_basis"),
        )
        level = "P0" if comparison.get("status") != "undecided" else "P1"
        payload = {
            "action": action,
            "equivalence": comparison,
            "lifted_dimensions": {
                "left": len(next(iter(lifted_left["initial"].values()))),
                "right": len(next(iter(lifted_right["initial"].values()))),
            },
            "evidence": tag(level, {"status": comparison.get("status")}, "specimen_bridge:monomial_lift_linear_equivalence"),
        }

    elif action == "pwl_bounded_equivalence":
        allowed = _COMMON_KEYS | {"left", "right", "alphabet", "horizon"}
        extra = set(req) - allowed
        if extra:
            raise ValueError(f"unsupported specimen_bridge fields: {sorted(extra)}")
        for k in ("left", "right", "alphabet", "horizon"):
            if k not in req:
                raise ValueError(f"missing required field: {k}")
        horizon = int(req["horizon"])
        if horizon <= 0:
            raise ValueError("horizon must be positive")
        sys_a = _pwl_system(req["left"])
        sys_b = _pwl_system(req["right"])
        alphabet = [Fraction(str(a)) for a in req["alphabet"]]
        equiv = _serialize_pwl(bounded_equivalence(sys_a, sys_b, alphabet, horizon))
        regions = _serialize_pwl(region_divergence(sys_a, sys_b, alphabet, horizon))
        level = "P0" if not equiv["equivalent"] else "P1"
        payload = {
            "action": action,
            "bounded_equivalence": equiv,
            "region_divergence": regions,
            "evidence": tag(level, {"horizon": horizon, "equivalent": equiv["equivalent"]}, "specimen_bridge:pwl_bounded_equivalence"),
        }

    elif action == "idempotency_certificate":
        allowed = _COMMON_KEYS | {"specimen", "operator_kind", "params"}
        extra = set(req) - allowed
        if extra:
            raise ValueError(f"unsupported specimen_bridge fields: {sorted(extra)}")
        if "specimen" not in req:
            raise ValueError("missing required field: specimen")
        roundtrip = check_bridge_roundtrip_identity(req["specimen"])
        operator_kind = req.get("operator_kind")
        op_cert = (
            classify_edit_operator_idempotency(req["specimen"], str(operator_kind), req.get("params"))
            if operator_kind is not None
            else None
        )
        payload = {
            "action": action,
            "roundtrip": roundtrip,
            "operator_idempotency": op_cert,
            "evidence": tag(
                "P0",
                {
                    "roundtrip_holds": roundtrip["holds"],
                    "operator_kind": operator_kind,
                    "operator_holds": op_cert["holds"] if op_cert is not None else None,
                },
                "specimen_bridge:idempotency_certificate",
            ),
        }

    else:
        raise ValueError(f"unknown specimen_bridge action: {action!r}")

    return specimen_done(worker, req, family="bridge", action=action, payload=payload)


def hint_of(req):
    return (
        "Choose action in {to_parametric, to_multilinear, training_certificate, execute_revision, "
        "monomial_lift_equivalence, pwl_bounded_equivalence, idempotency_certificate} for exact rational specimen bridges and decidability islands."
    )
