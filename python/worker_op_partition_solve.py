"""Derive atlas.partition_shift/1 from declared observations without a model forward."""
from worker_contracts import required_port
from worker_protocol import schema_id

operation_effect = "pure"
operation_ports = {"inputs": {"law": required_port("partition_law"),
                               "goal": required_port("partition_goal")},
                   "output":schema_id("partition_shift")}
operation_required = []


def op_partition_solve(worker, req):
    from atlas_runtime.partition_intervention import solve
    result=solve(req["law"], req["goal"])
    return [{"done":{"output":{"schema":result["schema"],"value":result},"n_forward":0,"device":"cpu"}}]
