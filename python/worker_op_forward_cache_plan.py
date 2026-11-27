"""Select measured observations to retain for a fixed future query workload."""
from atlas_runtime.forward_cache_plan import SCHEMA
from worker_inputs import reject_unsupported_primitives

operation_ports = {"inputs": {}, "output": SCHEMA}
operation_required = ["cache", "queries"]
operation_effect = "write"


def op_forward_cache_plan(worker, request):
    from atlas_runtime.forward_cache_plan import plan_workload

    reject_unsupported_primitives(request)
    report = plan_workload(worker, request)
    return [{"done": {"output": {"schema": SCHEMA, "value": report},
                      "n_forward": 0, "device": worker.device}}]
