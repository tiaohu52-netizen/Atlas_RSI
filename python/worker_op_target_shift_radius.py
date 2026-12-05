"""Return a worst external-target law and its smallest sign-reversing shift."""
from worker_contracts import typed_output
from atlas_runtime.loss_panel import CONTRAST_SCHEMA
from worker_protocol import schema_id

SCHEMA = schema_id("target_shift_radius")
operation_description = "给出有限总变差位移下最坏的目标律，以及让它符号反转的最小位移距离。"
operation_when_not = "要么给已测的材料损失对比与每个材料的参考权重，要么给成对对齐的 logits，两种不能混着给；材料标签与参考权重对不齐、logits 形状不一致都直接报错；它只算位移口径，不判定哪条材料重要。"

operation_effect = "pure"
operation_ports = {"inputs":{"loss_changes":{"schema":CONTRAST_SCHEMA,"required":True}}, "output": SCHEMA}
operation_goals = [
   "给出最坏外生目标律及其最小符号反转位移", "目标漂移半径", "worst external target law and smallest sign reversing shift",
   "target shift radius from a material loss contrast", "外生目标律与漂移半径"]
operation_request = {"output_contract": SCHEMA}
operation_required = ["loss_changes", "reference_weights"]
operation_port_gap = "A measured material contrast uses named reference weights. Direct requests also accept indexed costs or paired aligned logits."

def op_target_shift_radius(worker, req):
    from atlas_runtime.target_shift_radius import measure
    return [{"done": {"output": typed_output(req,measure(req),SCHEMA), "n_forward":0, "device":"cpu"}}]
