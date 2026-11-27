"""Exact minimal measurement languages and counterexample pairs on finite fictional surfaces."""

from atlas_runtime.specimens.oracle import study
from worker_contracts import specimen_done
from worker_protocol import schema_id

operation_effect = "pure"
operation_readout = False
operation_ports = {"inputs": {}, "output": schema_id("specimen_operator_report")}
operation_request = {"output_contract": schema_id("specimen_operator_report")}
operation_required = ["source", "operators", "steps"]
operation_goals = [
    "derive exact minimal measurement language and missing-edge counterexamples on finite specimens",
    "verify plan sufficiency over multilinear surface corners without executing neural forwards",
]
operation_port_gap = "The request carries an inline specimen declaration or local path, operators and targets."


def op_specimen_oracle(worker, req):
    allowed = {"op", "version", "interface", "operation", "channel", "evidence_refs", "caliber_ref",
               "provenance_ref", "output_contract", "persist_to_store",
               "source", "operators", "steps", "targets", "plan", "witness", "limits"}
    if set(req) - allowed:
        raise ValueError(f"unsupported specimen_oracle fields: {sorted(set(req) - allowed)}")
    limits = req.get("limits", {})
    if not isinstance(limits, dict):
        raise ValueError("limits must be an object")
    result = study(req["source"], req["operators"], req["steps"], targets=req.get("targets"),
                   plan=req.get("plan"), witness=req.get("witness", True), **limits)
    if result["status"] != "ready":
        if worker is not None:
            worker.exit_code = 1
        return [{"error": {
            "type": "OracleStudyFailure",
            "message": "specimen oracle study failed: %s" % result["status"],
            "where": "specimen_oracle",
            "hint": "Inspect error.report for the budget detail or the invalid input.",
            "report": result,
        }}]
    return specimen_done(worker, req, family="oracle", action="study", payload=result, status=result["status"])


def hint_of(req):
    return ("Declare operators, steps and optional targets/plan. The answer is the exact minimal "
            "measurement language; an indecisive plan comes with a counterexample pair of models.")
