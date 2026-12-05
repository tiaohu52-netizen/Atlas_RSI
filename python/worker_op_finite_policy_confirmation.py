"""Evaluate fixed candidate policies on a declared finite sampling frame."""

from atlas_runtime.cache_policy_assessment import CACHE_POLICY_MEASUREMENTS_SCHEMA
from atlas_runtime.finite_policy_confirmation import FINITE_POLICY_CONFIRMATION_SCHEMA, confirm
from worker_contracts import typed_output

operation_description = "在声明好的有限抽样框上评估固定的候选策略，给出确认报告。"
operation_when_not = "它只覆盖声明过的有限抽样框，框外的行为不在结论范围；study、frozen、panel 要齐备，它也不自己重跑抽样。"

operation_ports = {"inputs": {"report": {"schema": CACHE_POLICY_MEASUREMENTS_SCHEMA, "required": True},
                              "sample_report": {"schema": CACHE_POLICY_MEASUREMENTS_SCHEMA, "required": False}},
                   "output": FINITE_POLICY_CONFIRMATION_SCHEMA}
operation_goals = [
   "在声明的有限抽样框上评估候选策略", "有限策略确认", "evaluate candidate policies on a declared finite sampling frame",
   "finite policy confirmation report", "有限抽样框上的策略确认"]
operation_request = {"output_contract": FINITE_POLICY_CONFIRMATION_SCHEMA}
operation_required = ["study", "frozen", "panel"]
operation_effect = "read"  # Report and panel references can name digest-bound local files.


def op_finite_policy_confirmation(worker, req):
    return [{"done": dict(output=typed_output(req, confirm(req), FINITE_POLICY_CONFIRMATION_SCHEMA),
                          device="cpu", n_forward=0)}]
