"""Fold external per-event expert losses without loading a model."""

from atlas_runtime.loss_panel import PANEL_SCHEMA
from atlas_runtime.prequential import REPORT_SCHEMA, event_losses, update
from worker_contracts import typed_output

operation_description = "把外部逐事件的专家损失折叠成预序列报告：每来一个事件就按当前后验更新混合权重，请求里带 state 可以接着上一段往下滚。"
operation_when_not = "它只折叠已经测好的损失，不跑前向也不重新打分：事件为空直接报错，事件里缺命名数值损失也报错；先验由调用方给，它不替你选专家也不替你做校准。"

operation_effect = "pure"
operation_ports = {
    "inputs": {"events": {"schema": PANEL_SCHEMA, "required": True}},
    "output": REPORT_SCHEMA,
}
operation_goals = [
   "不装载模型地折叠逐事件专家损失", "预序列专家损失报告", "fold external per event expert losses into a prequential report",
   "prequential loss report without model load", "预序列专家损失"]
operation_request = {"output_contract": REPORT_SCHEMA}
operation_required = ["events"]


def op_prequential(worker, req):
    output = typed_output(req, None, REPORT_SCHEMA)
    state = req.get("state")
    result = None
    for losses in event_losses(req["events"]):
        result = update(losses, prior=req.get("prior") if state is None else None, state=state)
        state = result["state"]
    if result is None:
        raise ValueError("at least one event is needed")
    output["value"] = result
    return [{"done":{"output":output,"device":"cpu","n_forward":0}}]
