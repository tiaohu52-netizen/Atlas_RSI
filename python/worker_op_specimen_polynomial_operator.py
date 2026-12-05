"""Transport exact declarative operators on parameterized polynomial specimens."""

from atlas_runtime.specimens.polynomial_operators import study_polynomial
from worker_contracts import specimen_done
from worker_protocol import schema_id

operation_description = "在参数化多项式样本与约束理想上搬运精确的声明式算子：逐点、微分、平均、系数改写与梯度训练五类算子都在代数层做，不跑模型前向。"
operation_when_not = "字段超出允许集合直接报错，状态不是 transportable 就当失败交回，失败报告会给出差异、理想不变性见证、域样本或耗尽的预算；它只对多项式样本有效，多线性面走 specimen_operator。"

operation_effect = "pure"
operation_readout = False
operation_ports = {"inputs": {}, "output": schema_id("specimen_operator_report")}
operation_request = {"output_contract": schema_id("specimen_operator_report")}
operation_required = ["source", "surrogate", "domain", "operators", "steps"]
operation_goals = [
    "transport exact declarative operators over parameterized polynomial specimens and constraint ideals",
]
operation_port_gap = "The request carries inline polynomial declarations and a declarative operator sequence."


def op_specimen_polynomial_operator(worker, req):
    if worker is not None:
        worker.exit_code = 0
    allowed = {"op", "version", "interface", "operation", "channel", "evidence_refs", "caliber_ref",
               "provenance_ref", "output_contract", "persist_to_store",
               "source", "surrogate", "domain", "operators", "steps", "limits"}
    if set(req) - allowed:
        raise ValueError(f"unsupported specimen_polynomial_operator fields: {sorted(set(req) - allowed)}")
    limits = req.get("limits", {})
    if not isinstance(limits, dict):
        raise ValueError("limits must be an object")
    result = study_polynomial(
        req["source"], req["surrogate"], req["domain"], req["operators"], req["steps"], **limits,
    )
    if result["status"] != "transportable":
        if worker is not None:
            worker.exit_code = 1
        return [{"error": {
            "type": "PolynomialOperatorStudyFailure",
            "message": "specimen polynomial operator study did not transport: %s" % result["status"],
            "where": "specimen_polynomial_operator",
            "hint": "Inspect error.report for the exact difference, ideal-invariance witness, domain sample, or exhausted budget.",
            "report": result,
        }}]
    return specimen_done(worker, req, family="polynomial_operator", action="study_polynomial", payload=result, status=result["status"])


def hint_of(req):
    return ("Declare exact polynomial outputs, an algebraic input domain, and pointwise, differential, "
            "averaging, coefficient-editing, or gradient-training operators; no model forward is executed.")
