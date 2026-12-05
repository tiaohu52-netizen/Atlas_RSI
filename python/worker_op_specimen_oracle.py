"""Exact minimal measurement languages and counterexample pairs on finite fictional surfaces."""

from atlas_runtime.compute_providers import ComputeRequest, invoke
from worker_contracts import specimen_done
from worker_protocol import schema_id

operation_description = "在有限虚构样本上求精确的最小测量语言，并在计划不足时给出缺边的反例模型对。"
operation_when_not = "只对有限虚构面有效，不跑神经前向；provider 失败或状态不是 ready 就当失败交回并置非零退出码。"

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
               "source", "operators", "steps", "targets", "plan", "witness", "limits", "backend"}
    if set(req) - allowed:
        raise ValueError(f"unsupported specimen_oracle fields: {sorted(set(req) - allowed)}")
    limits = req.get("limits", {})
    if not isinstance(limits, dict):
        raise ValueError("limits must be an object")
    inputs = {"source": req["source"], "operators": req["operators"], "steps": req["steps"]}
    for key in ("targets", "plan", "witness"):
        if key in req:
            inputs[key] = req[key]
    params = {"limits": limits}
    if "backend" in req:
        params["backend"] = req["backend"]
    result = invoke(ComputeRequest("specimen-oracle", "oracle.study", inputs, params), family="structural")
    if result.status == "ready":
        report = result.value
    else:
        report = next((dict(issue.get("report") or {}) for issue in result.issues if issue.get("report")), None)
        if report is None:
            report = {"schema": "atlas-specimen-oracle-study-v1", "status": result.status,
                      "error": result.issues[0]["message"] if result.issues else "oracle provider failed"}
    result = report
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
