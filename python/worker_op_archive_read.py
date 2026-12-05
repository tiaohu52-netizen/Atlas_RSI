"""Open a research result by source, type and digest, including in a different destination store."""
from atlas_runtime.research_archive import read_value

operation_description = "按来源、类型与摘要打开一条研究结果（可跨目标存储）。"
operation_when_not = "只列目录、不取内容时用 archive_catalog。"

operation_effect="read"
operation_required=["ref"]
operation_goals = [
   "按来源、类型与摘要读取归档研究结果", "跨 store 读取归档值", "read an archived research result by source type and digest",
   "open an archived value into a different destination store", "归档研究结果读取"]
operation_port_gap="The output type belongs to the selected and verified archive binding."


def op_archive_read(worker,req):
    ref=req["ref"]
    if "checkpoint_guard" in req:
        from atlas_runtime.research_context import checkpoint_fingerprint
        guard=req["checkpoint_guard"]
        if checkpoint_fingerprint(guard["model"])!=guard["checkpoint"]:
            raise ValueError("checkpoint changed after research planning")
    value=read_value(req.get("work"),ref,store=req.get("store"),max_bytes=req.get("max_bytes"))
    return [{"done":{"output":{"schema":ref["schema"],"value":value},"n_forward":0,"device":"cpu"}}]
