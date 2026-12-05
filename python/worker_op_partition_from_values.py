"""Compute a new partition on previously retained full vocabulary scores."""
from worker_protocol import schema_id

operation_description = "用已保留的全词表分数按给定分区定义投影出分区赔率（纯计算，不做模型前向）。"
operation_when_not = "它只消费已量好的全词表分数与分区定义，不替你重新取分数；分组必须命名、互不重叠且索引落在分数宽度内，未覆盖的词表部分要显式命名为 remainder。"

operation_effect="pure"
operation_ports={"inputs":{"scores":{"schema":schema_id("vocabulary_logits"),"required":True},
                          "definition":{"schema":schema_id("partition_definition"),"required":True}},
                 "output":schema_id("partition_odds")}
operation_goals = [
   "用已保留的全词表分数算新的分区", "分区赔率投影", "compute a new partition from retained vocabulary logits",
   "partition odds projection from full vocabulary scores", "词表分数分区"]
operation_required=[]


def op_partition_from_values(worker,req):
    import torch
    from atlas_runtime.forward_projections.partition_odds import project
    result=project(torch.tensor(req["scores"],dtype=torch.float64),req["definition"])
    return [{"done":{"output":{"schema":result["schema"],"value":result},"n_forward":0,"device":"cpu"}}]
