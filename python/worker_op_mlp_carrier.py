"""Decompose a measured detector-bias edit into context-dependent activation and physical output-column writes."""

operation_description = "把已测的检测器偏置改写分解为上下文相关的激活改写与物理输出列写入，产出成对的物理干预报告。"
operation_when_not = "它要独占模型工作区（驻留会话激活时直接报错）并做真实权重事务与前向，不是离线算术；权重回滚失败会卸载模型并抛错。"

operation_effect = "mutate"
operation_required = ["model", "edit", "panels", "control_tolerance", "fingerprint_chunk_bytes", "tile_elements"]
operation_goals = [
   "把检测器偏置改写分解为上下文相关激活与物理输出列写入", "MLP 载体分解",
   "decompose a detector bias edit into activation and output column writes",
   "MLP carrier decomposition report", "MLP 输出列写入分解"]
operation_port_gap = "The report contains a paired physical intervention within a reversible parent-state transaction."

def op_mlp_carrier(worker,req):
    from atlas_runtime.mlp_carrier import measure
    from atlas_runtime.parameter_edit import ParameterEditRestoreError
    if getattr(worker,"_live_generation",None) is not None:raise ValueError("finish the active live session before MLP study")
    spec=req["model"];loaded=worker.load(spec)
    try:r=measure(loaded,req,worker.device)
    except ParameterEditRestoreError:
        worker.unload(spec)
        raise
    return [{"done":{"output":{"schema":"application/json","value":r},"device":worker.device,"n_forward":r["forward_calls"]}}]
