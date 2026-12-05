"""Select measured observations to retain for a fixed future query workload."""
from atlas_runtime.forward_cache_plan import SCHEMA
from worker_inputs import reject_unsupported_primitives

operation_description = "为一个固定的后续查询负载，从已测观测里挑出该保留的前向缓存。"
operation_when_not = "它做保留计划而不是执行：没有已测好的观测就无从挑选；也别拿它当缓存精度结论。"

operation_ports = {"inputs": {}, "output": SCHEMA}
operation_goals = [
   "为固定查询负载挑选要保留的观测缓存", "前向缓存保留计划", "plan which forward cache observations to retain",
   "forward cache retention plan for a future query workload", "查询负载下的缓存保留"]
operation_required = ["cache", "queries"]
operation_effect = "write"


def op_forward_cache_plan(worker, request):
    from atlas_runtime.forward_cache_plan import plan_workload

    reject_unsupported_primitives(request)
    report = plan_workload(worker, request)
    return [{"done": {"output": {"schema": SCHEMA, "value": report},
                      "n_forward": 0, "device": worker.device}}]
