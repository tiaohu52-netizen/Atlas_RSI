"""F3 calibration, intervention controls, and native Atlas formula evaluation for fictional models.

Connects `rsi_calibration`, `intervention_controls`, and native `atlas compute run` / compiled formulas
into a unified, planner-eligible Worker operation.
"""

from __future__ import annotations

from fractions import Fraction
import json
import pathlib
import subprocess
import tempfile

from atlas_runtime.contract.generated import schema_id
from atlas_runtime.paths import native_executable
from atlas_runtime.specimens.evidence_levels import tag
from atlas_runtime.specimens.intervention_controls import (
    InterventionSpecimen,
    cross_checkpoint_naive,
    decompose_cross_checkpoint,
    within_object_effect,
)
from atlas_runtime.specimens.rsi_calibration import calibration_report, scenario_grid
from worker_contracts import specimen_done
from worker_protocol import schema_id as protocol_schema_id

_REPORT_SCHEMA = protocol_schema_id("specimen_operator_report")
operation_description = "在虚构模型上做三类认识论校准：RSI 接受与否决规则的误收误拒率、干预效应与初始化混淆的分解，以及 Atlas 内建公式在样本读数上的原生求值。"
operation_when_not = "三个动作互不相通：公式求值要调本机的原生 atlas 可执行文件，跑不起来会回 AtlasFormulaEvalFailure；RSI 校准的伤害标签由生成模型独立给出，不用被测规则自证；它只对虚构样本有效。"

operation_effect = "pure"
operation_readout = False
operation_ports = {"inputs": {}, "output": _REPORT_SCHEMA}
operation_request = {"output_contract": _REPORT_SCHEMA}
operation_required = ["action"]
operation_goals = [
    "calibrate RSI acceptance/veto rules on independent generative harm labels",
    "separate intervention effects from initialization confounding and evaluate Atlas compiled formulas on specimen readouts",
]
operation_port_gap = "Supply `action` in {rsi_calibration, intervention_control, atlas_formula_eval}."
operation_modes = {
    "rsi_calibration": {
        "request": {"action": "rsi_calibration"},
        "ports": {"inputs": {}, "output": _REPORT_SCHEMA},
        "required": ["drift_levels", "gap_levels", "harm_threshold", "drift_harm_slope", "seed_guard", "max_final_drift"],
        "effect": "pure",
        "goals": ["measure exact false-accept and false-reject rates of RSI veto rules over exhaustive harm scenarios"],
    },
    "intervention_control": {
        "request": {"action": "intervention_control"},
        "ports": {"inputs": {}, "output": _REPORT_SCHEMA},
        "required": ["control", "intervened", "k", "xs"],
        "effect": "pure",
        "goals": ["decompose cross-checkpoint confounding into intervention and initialization components"],
    },
    "atlas_formula_eval": {
        "request": {"action": "atlas_formula_eval"},
        "ports": {"inputs": {}, "output": _REPORT_SCHEMA},
        "required": ["formula", "inputs"],
        "effect": "read",
        "goals": ["evaluate one of Atlas's compiled built-in formulas via native compute engine on specimen values"],
    },
}

_COMMON_KEYS = {
    "op", "version", "interface", "operation", "channel", "evidence_refs",
    "caliber_ref", "provenance_ref", "output_contract", "persist_to_store", "action",
}


def _serialize_fractions(obj):
    if isinstance(obj, Fraction):
        return {"rational": str(obj), "float": float(obj)}
    if isinstance(obj, dict):
        return {k: _serialize_fractions(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_serialize_fractions(v) for v in obj]
    return obj


def op_specimen_epistemic(worker, req):
    if worker is not None:
        worker.exit_code = 0
    action = req.get("action")
    if not action or not isinstance(action, str):
        raise ValueError("missing required field: action")

    if action == "rsi_calibration":
        allowed = _COMMON_KEYS | {
            "drift_levels", "gap_levels", "harm_threshold", "drift_harm_slope",
            "unmeasured_levels", "seed_guard", "max_final_drift",
        }
        if set(req) - allowed:
            raise ValueError(f"unsupported fields: {sorted(set(req) - allowed)}")
        for k in ("drift_levels", "gap_levels", "harm_threshold", "drift_harm_slope", "seed_guard", "max_final_drift"):
            if k not in req:
                raise ValueError(f"missing required field: {k}")
        drifts = [Fraction(str(v)) for v in req["drift_levels"]]
        gaps = [Fraction(str(v)) for v in req["gap_levels"]]
        unmeasured = [Fraction(str(v)) for v in req["unmeasured_levels"]] if req.get("unmeasured_levels") is not None else None
        scenarios = scenario_grid(
            drifts,
            gaps,
            Fraction(str(req["harm_threshold"])),
            Fraction(str(req["drift_harm_slope"])),
            unmeasured_levels=unmeasured,
        )
        seed_guard = {"first_gap": Fraction(str(req["seed_guard"]["first_gap"]))}
        report = _serialize_fractions(calibration_report(scenarios, seed_guard, Fraction(str(req["max_final_drift"]))))
        payload = {
            "action": action,
            "calibration": report,
            "evidence": tag("P0", {"total": report["total"], "counts": report["counts"]}, "specimen_epistemic:rsi_calibration"),
        }

    elif action == "intervention_control":
        allowed = _COMMON_KEYS | {"control", "intervened", "k", "xs"}
        if set(req) - allowed:
            raise ValueError(f"unsupported fields: {sorted(set(req) - allowed)}")
        for k in ("control", "intervened", "k", "xs"):
            if k not in req:
                raise ValueError(f"missing required field: {k}")
        c_spec, i_spec = req["control"], req["intervened"]
        k = Fraction(str(req["k"]))
        xs = [Fraction(str(x)) for x in req["xs"]]
        c_factory = lambda: InterventionSpecimen(c_spec["a"], c_spec["b"])
        i_factory = lambda: InterventionSpecimen(i_spec["a"], i_spec["b"])
        within = within_object_effect(c_factory, k, xs)
        naive = cross_checkpoint_naive(c_factory, i_factory, xs)
        decomposed = decompose_cross_checkpoint(c_factory, i_factory, xs)
        payload = {
            "action": action,
            "within_object_effect": _serialize_fractions(within),
            "cross_checkpoint_naive": _serialize_fractions(naive),
            "decomposition": _serialize_fractions(decomposed),
            "evidence": tag("P0", {"decomposition_exact": decomposed["decomposition_exact"]}, "specimen_epistemic:intervention_control"),
        }

    elif action == "atlas_formula_eval":
        allowed = _COMMON_KEYS | {"formula", "inputs", "unit", "formula_sources", "computation"}
        if set(req) - allowed:
            raise ValueError(f"unsupported fields: {sorted(set(req) - allowed)}")
        if "computation" in req:
            doc = req["computation"]
        else:
            for k in ("formula", "inputs"):
                if k not in req:
                    raise ValueError(f"missing required field: {k}")
            unit = str(req.get("unit", "scalar"))
            inputs_dict = req["inputs"]
            if not isinstance(inputs_dict, dict) or not inputs_dict:
                raise ValueError("inputs must be a non-empty object mapping port names to numbers/arrays")
            comp_inputs = [
                {"id": name, "role": "artifact", "unit": unit, "value": val}
                for name, val in inputs_dict.items()
            ]
            args = [{"port": name, "input": name} for name in inputs_dict]
            doc = {
                "schema": schema_id("computation"),
                "id": f"specimen-eval-{req['formula']}",
                "inputs": comp_inputs,
                "nodes": [{
                    "id": "eval",
                    "op": str(req["formula"]),
                    "level": "l2",
                    "args": args,
                    "outputs": [{"name": "value", "identity": {"unit": unit, "estimator": "analytic"}}],
                }],
                "outputs": [{
                    "id": "result",
                    "node": "eval",
                    "port": "value",
                    "quantity": "formula_value",
                    "unit": unit,
                    "estimator": "analytic",
                }],
            }
            if req.get("formula_sources"):
                doc["meta"] = {"formula_sources": req["formula_sources"]}
        executable = native_executable()
        with tempfile.TemporaryDirectory(prefix="atlas-specimen-formula-") as td:
            in_path = pathlib.Path(td) / "computation.json"
            out_path = pathlib.Path(td) / "result.json"
            in_path.write_text(json.dumps(doc), encoding="utf-8")
            proc = subprocess.run(
                [executable, "compute", "run", str(in_path), "--out", str(out_path)],
                text=True,
                encoding="utf-8",
                capture_output=True,
                check=False,
                timeout=30,
            )
            if proc.returncode != 0 or not out_path.is_file():
                if worker is not None:
                    worker.exit_code = 1
                return [{"error": {
                    "type": "AtlasFormulaEvalFailure",
                    "message": proc.stderr.strip() or proc.stdout.strip() or f"atlas compute run exited {proc.returncode}",
                    "where": "specimen_epistemic",
                    "hint": "Check formula name (`atlas compute` / `compute.evaluate`), inputs, and unit consistency.",
                }}]
            evaluated = json.loads(out_path.read_text(encoding="utf-8"))
        formula_id = req.get("formula") or doc.get("id")
        payload = {
            "action": action,
            "formula": formula_id,
            "evaluation": evaluated,
            "evidence": tag("P0", {"formula": formula_id}, "specimen_epistemic:atlas_formula_eval"),
        }

    else:
        raise ValueError(f"unknown specimen_epistemic action: {action!r}")

    return specimen_done(worker, req, family="epistemic", action=action, payload=payload)


def hint_of(req):
    return (
        "Choose action in {rsi_calibration, intervention_control, atlas_formula_eval} for non-circular "
        "RSI gate calibration, within-object causal decomposition, or native compiled formula evaluation."
    )
