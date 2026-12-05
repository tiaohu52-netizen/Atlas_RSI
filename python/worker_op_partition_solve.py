"""Derive atlas.partition_shift/1 from declared observations without a model forward."""
from worker_contracts import required_port
from worker_protocol import schema_id

operation_description = "按分区目标求解最小位移：给出每组目标质量约束下的最小 logit 位移（纯求解，不做前向）。"
operation_when_not = "目标要给全每一组的目标质量且和为一，每行还要有非负上下文权重与正的容差和迭代上限；它求的是位移程序，最终响应用 partition_response。"

operation_effect = "pure"
operation_ports = {"inputs": {"law": required_port("partition_law"),
                               "goal": required_port("partition_goal")},
                   "output":schema_id("partition_shift")}
operation_goals = [
   "按分区目标求解最小位移", "分区位移求解", "solve the partition shift for a declared goal",
   "derive partition shift from law and goal", "分区目标的最小位移"]
operation_required = []


def op_partition_solve(worker, req):
    from atlas_runtime.partition_intervention import solve
    result=solve(req["law"], req["goal"])
    return [{"done":{"output":{"schema":result["schema"],"value":result},"n_forward":0,"device":"cpu"}}]
