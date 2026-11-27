"""Derive atlas.partition_law/1 from declared observations without a model forward."""
from worker_protocol import schema_id

operation_effect = "pure"
operation_ports = {"inputs": {"odds": {"schema":schema_id("partition_odds"), "required":True}},
                   "output":schema_id("partition_law")}
operation_required = []


def op_partition_law(worker, req):
    from atlas_runtime.partition_intervention import law
    result=law(req["odds"])
    return [{"done":{"output":{"schema":result["schema"],"value":result},"n_forward":0,"device":"cpu"}}]
