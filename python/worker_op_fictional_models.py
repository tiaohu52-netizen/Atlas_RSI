"""worker_op_fictional_models -- op=fictional_models: the single entry point to
Atlas's fictional-model system.

One operation answers "which fictional models exist, what can each one do, and what must
it never be used for", and it runs the standing instrument gate against the F3
calibration standard. The content comes from the registry data table
(atlas_runtime/data/fictional_models.json), never from a second hand-written list, so the
answer cannot drift away from the implementations it describes.

Actions:
  list         the catalogue, optionally filtered by role / precision / stratum / module
  describe     one object by id
  self_check   the registry census: completeness (an unregistered module is an orphan
               and a failure) and consistency
  gate         run the standing instrument gate; a gate that convicts an instrument is a
               failed operation, not a footnote
  certificate  the receipt of the gate run -- the artifact an RSI round carries when it
               claims that a round's improvement is real
"""

from __future__ import annotations

from typing import Any, Dict, List

from atlas_runtime.specimens import registry
from atlas_runtime.specimens.instrument_check import certificate, run_gate
from worker_contracts import specimen_done

operation_effect = "read"
operation_readout = False  # the catalogue and the gate report are not model measurements
operation_required = ["action"]
operation_goals = [
    "列出全部虚构模型对象及其角色、精度层级、能力与禁令",
    "run the standing F3 instrument gate against the calibration standard",
    "issue the instrument certificate an RSI round carries",
    "list fictional models and run the F3 calibration standard gate",
    "虚构模型注册表与校准标准闸门",
]
operation_description = (
    "结构化列出 Atlas 的全部虚构模型对象（角色、精度层级、可支持什么、禁止什么），"
    "并可对 F3 校准标准跑常设仪器闸门、签发仪器证书")
operation_when_not = (
    "不要用它做测量或取读数：它是目录与自检，不是观测仪器；"
    "也不要把它当作与真实模型等价的结论")


def op_fictional_models(worker: Any, req: Dict[str, Any]) -> List[Dict[str, Any]]:
    allowed = {"op", "version", "interface", "operation", "channel", "evidence_refs",
               "caliber_ref", "provenance_ref", "output_contract", "persist_to_store",
               "action", "id", "role", "precision", "stratum", "module"}
    unknown = sorted(set(req) - allowed)
    if unknown:
        raise ValueError("unsupported fictional_models fields: %s" % unknown)
    for key in operation_required:
        if key not in req:
            raise ValueError("missing required field: %s" % key)

    action = req["action"]
    if action == "list":
        payload = registry.describe(role=req.get("role"), precision=req.get("precision"),
                                    stratum=req.get("stratum"), module=req.get("module"))
        status = "ready"
    elif action == "describe":
        ident = req.get("id")
        if not ident:
            raise ValueError("describe needs an id")
        row = registry.entry(ident)
        if row is None:
            raise ValueError("unknown fictional-model object: %s" % ident)
        payload = {"schema": registry.CATALOGUE_SCHEMA, "count": 1, "entries": [row]}
        status = "ready"
    elif action == "self_check":
        payload = registry.self_check()
        status = "ready" if payload["status"] == "ok" else "failed"
    elif action == "gate":
        payload = run_gate()
        status = payload["status"]
    elif action == "certificate":
        payload = certificate()
        status = "ready" if payload.get("verdict") == "pass" else "failed"
    else:
        raise ValueError(
            "unknown action %r: use list, describe, self_check, gate or certificate" % action)

    if status in ("failed", "fail") and worker is not None:
        worker.exit_code = 1
    return specimen_done(worker, req, family="fictional_models", action=action,
                         payload=payload, status=status)


def hint_of(req):
    return ("Action list gives the whole catalogue with each object's role, precision "
            "stratum, admissible evidence and forbidden uses; action gate runs the "
            "standing F3 calibration standard and convicts any instrument whose placebo "
            "reading is not exactly zero; action certificate issues the receipt that an "
            "RSI round attaches when it claims an effect.")
