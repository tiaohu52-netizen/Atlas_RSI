"""Compute a new partition on previously retained full vocabulary scores."""
from worker_protocol import schema_id

operation_effect="pure"
operation_ports={"inputs":{"scores":{"schema":schema_id("vocabulary_logits"),"required":True},
                          "definition":{"schema":schema_id("partition_definition"),"required":True}},
                 "output":schema_id("partition_odds")}
operation_required=[]


def op_partition_from_values(worker,req):
    import torch
    from atlas_runtime.forward_projections.partition_odds import project
    result=project(torch.tensor(req["scores"],dtype=torch.float64),req["definition"])
    return [{"done":{"output":{"schema":result["schema"],"value":result},"n_forward":0,"device":"cpu"}}]
