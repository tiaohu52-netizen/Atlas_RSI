"""Derive atlas.partition_response/1 from declared observations without a model forward."""
from worker_contracts import required_port
from worker_protocol import schema_id

operation_effect = "pure"
operation_ports = {"inputs": {"law": required_port("partition_law"),
                               "program": required_port("partition_shift")},
                   "output":schema_id("partition_response")}
operation_required = []


def op_partition_response(worker, req):
    from atlas_runtime.partition_intervention import response
    result=response(req["law"], req["program"])
    return [{"done":{"output":{"schema":result["schema"],"value":result},"n_forward":0,"device":"cpu"}}]
