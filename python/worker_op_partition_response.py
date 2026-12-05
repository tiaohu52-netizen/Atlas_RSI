"""Derive atlas.partition_response/1 from declared observations without a model forward."""
from worker_contracts import required_port
from worker_protocol import schema_id

operation_description = "由分区律与位移程序推出分区响应（纯推导，不做模型前向）。"
operation_when_not = "位移程序与分区律必须指同一被测主体、分组与坐标，否则报错；被排除的分组要显式声明为零编辑质量，不能默认忽略。"

operation_effect = "pure"
operation_ports = {"inputs": {"law": required_port("partition_law"),
                               "program": required_port("partition_shift")},
                   "output":schema_id("partition_response")}
operation_goals = [
   "从分区律与位移程序导出分区响应", "分区响应推导", "derive the partition response from law and program",
   "partition response without a model forward", "分区响应"]
operation_required = []


def op_partition_response(worker, req):
    from atlas_runtime.partition_intervention import response
    result=response(req["law"], req["program"])
    return [{"done":{"output":{"schema":result["schema"],"value":result},"n_forward":0,"device":"cpu"}}]
