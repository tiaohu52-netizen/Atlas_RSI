"""Derive atlas.partition_law/1 from declared observations without a model forward."""
from worker_protocol import schema_id

operation_description = "从分区赔率导出分区律（纯代数推导，不做模型前向）。"
operation_when_not = "它只接受 partition_odds 类型的赔率对象；赔率里的对比行与实测位置、分组对不上时直接报错，不会替你补齐。"

operation_effect = "pure"
operation_ports = {"inputs": {"odds": {"schema":schema_id("partition_odds"), "required":True}},
                   "output":schema_id("partition_law")}
operation_goals = [
   "从分区赔率导出分区律", "分区律推导", "derive the partition law from declared partition odds",
   "partition law without a model forward", "分区律"]
operation_required = []


def op_partition_law(worker, req):
    from atlas_runtime.partition_intervention import law
    result=law(req["odds"])
    return [{"done":{"output":{"schema":result["schema"],"value":result},"n_forward":0,"device":"cpu"}}]
