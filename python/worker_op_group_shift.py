"""Compute a caller-defined distribution shift over paired group readings with no model load."""

from atlas_runtime.group_shift import GROUP_SHIFT_SCHEMA, group_shift
from atlas_runtime.loss_panel import CONTRAST_SCHEMA
from worker_contracts import typed_output

operation_description = "按调用方给的分组变化与参考先验，算 KL 半径内的最坏分组均值漂移（纯计算，不加载模型）。"
operation_when_not = "分组名与先验对不齐、先验没归一或半径为负或非有限时它直接报错；先验概率为零的分组会被排除在支撑之外；它只给漂移上界，不判定哪一组重要。"

operation_effect = "pure"
operation_required = ["prior", "radius_nats"]
operation_ports = {"inputs": {"changes": {"schema": CONTRAST_SCHEMA, "required": True}}, "output": GROUP_SHIFT_SCHEMA}
operation_goals = [
   "按分组读数算调用方定义的分布漂移", "分组漂移半径", "compute a caller defined group distribution shift",
   "group shift radius from paired group readings", "分组分布漂移"]
operation_request = {"output_contract": GROUP_SHIFT_SCHEMA}


def op_group_shift(worker, req):
    changes = req["changes"]
    if isinstance(changes, dict) and changes.get("schema") == CONTRAST_SCHEMA:
        changes = changes.get("changes")
        if not isinstance(changes, dict):
            raise ValueError("a material loss contrast must carry named changes")
    result = group_shift(changes, req["prior"], req["radius_nats"])
    return [{"done": {"output": typed_output(req, result, GROUP_SHIFT_SCHEMA), "n_forward": 0, "device": "cpu"}}]
