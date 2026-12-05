"""Unified operator contract worker: one public entry for both specimen representations.

Routes finite multilinear surfaces and parametric polynomial specimens to their exact engines
under the unified certificate envelope (specimens/operator_contract.py). Fail-closed: unknown
formats, unsupported fields and engine failures are explicit errors, never silent fallbacks.
"""

from atlas_runtime.specimens.operator_contract import study_unified
from worker_contracts import specimen_done
from worker_protocol import schema_id

operation_description = "把声明的符号算子在两份虚构样本之间做精确迁移：多线性面与参数多项式各走自己的精确引擎，统一收敛到一份证书信封。"
operation_when_not = "字段超出允许集合、格式不认识或引擎失败都直接报错，不做静默兜底；状态不是 transportable/ready 就当失败交回；它只对符号样本有效，真实权重模型用 forward/attention 系列操作。"

operation_effect = "pure"
operation_readout = False
operation_ports = {"inputs": {}, "output": schema_id("specimen_operator_report")}
operation_request = {"output_contract": schema_id("specimen_operator_report")}
operation_required = ["source", "surrogate", "domain", "operators", "steps"]
operation_goals = [
    "exact transport of declared symbolic operators across fictional specimens",
    "verify multilinear and parametric-polynomial operator equivalence without model forward passes",
]
operation_port_gap = "The request carries inline specimen declarations, domain, operators and steps."


def op_specimen_operator(worker, req):
    allowed = {"op", "version", "interface", "operation", "channel", "evidence_refs", "caliber_ref",
               "provenance_ref", "output_contract", "persist_to_store",
               "source", "surrogate", "domain", "operators", "steps", "limits"}
    if set(req) - allowed:
        raise ValueError(f"unsupported specimen_operator fields: {sorted(set(req) - allowed)}")
    for key in operation_required:
        if key not in req:
            raise ValueError(f"missing required field: {key}")
    limits = req.get("limits", {})
    if not isinstance(limits, dict):
        raise ValueError("limits must be an object")
    try:
        result = study_unified(req["source"], req["surrogate"], req["domain"],
                               req["operators"], req["steps"], **limits)
    except ValueError as exc:
        if worker is not None:
            worker.exit_code = 1
        return [{"error": {
            "type": "OperatorContractRouting",
            "message": str(exc),
            "where": "specimen_operator",
            "hint": "Register the specimen format or fix the declaration; unknown formats are never guessed.",
        }}]
    if result["status"] not in ("transportable", "ready"):
        if worker is not None:
            worker.exit_code = 1
        return [{"error": {
            "type": "OperatorStudyFailure",
            "message": "unified operator study failed: %s" % result["status"],
            "where": "specimen_operator",
            "hint": "Inspect error.report for admissibility, budget or domain detail.",
            "report": result,
        }}]
    return specimen_done(worker, req, family="operator", action="study_unified", payload=result, status=result["status"])


def hint_of(req):
    return ("Declare source/surrogate specimens (multilinear or parametric-polynomial), domain, "
            "operators and steps. The answer is the unified certificate envelope — exact (P0) "
            "regardless of which engine executed it.")
