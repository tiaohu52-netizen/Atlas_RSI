"""Compare learned token-row assignments, feature directions and consistent relabelings."""

operation_description = "比较学到的 token 行指派与特征方向，并检查重标号是否一致。"
operation_when_not = "驻留生成会话开着时不能用（需要自己的父状态事务）；它比的是坐标结构，不给损失或质量结论。"

operation_effect = "read"
operation_required = ["model", "panel", "edit", "row_seed", "feature_seed", "microbatch",
                      "fingerprint_chunk_bytes", "tile_elements"]
operation_goals = [
   "比较学到的 token 行指派、特征方向与一致重标号", "词表载体坐标对比", "compare token row assignments and feature directions",
   "consistent relabeling check on carrier coordinates", "token 行指派与特征方向"]
operation_port_gap = "Permutation comparisons and their frozen edit witnesses remain a study-specific JSON report."


def op_carrier_coordinates(worker,req):
    from atlas_runtime.carrier_coordinates import study
    from atlas_runtime.parameter_edit import ParameterEditRestoreError
    if getattr(worker,"_live_generation",None) is not None:
        raise ValueError("this study needs its own parent-state transaction")
    spec=req["model"]
    loaded=worker.load(spec)
    try:
        value=study(loaded,req,worker.device)
    except ParameterEditRestoreError:
        worker.unload(spec)
        raise
    return [{"done":dict(output={"schema":"application/json","value":value},device=worker.device,n_forward=value["forwards"])}]
