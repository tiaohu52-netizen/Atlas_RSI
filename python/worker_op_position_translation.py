"""Measure causal positional-coordinate translations on a fixed external reference panel."""

operation_description = "在固定的外部参考面板上测量位置坐标平移的因果效应，用成对试验把模型数值精度与 FP32 参考分开。"
operation_when_not = "它需要独占的父状态事务（驻留会话激活时报错）与真实前向；产出没有类型化消费方，要接着用得自己接上。"

operation_effect = "mutate"
operation_required = ["model", "panel", "position_offsets", "control_tolerance", "microbatch", "edit",
                      "fingerprint_chunk_bytes", "tile_elements"]
operation_goals = [
   "在固定外部参考面板上测量位置坐标平移的因果效应", "位置平移因果测量", "measure causal positional coordinate translation",
   "position translation with numerical precision controls", "位置坐标平移因果"]
operation_port_gap = "Paired trials distinguish model numerical precision from FP32 references. The report has no typed consumer."


def op_position_translation(worker,req):
    from atlas_runtime.position_translation import run
    from atlas_runtime.parameter_edit import ParameterEditRestoreError
    if getattr(worker,"_live_generation",None) is not None:
        raise ValueError("use a separate parent-state transaction for positional interventions")
    spec=req["model"]
    loaded=worker.load(spec)
    try:
        result=run(loaded,req,worker.device)
    except ParameterEditRestoreError:
        worker.unload(spec)
        raise
    return [{"done":dict(output={"schema":"application/json","value":result},n_forward=result["forwards"],device=worker.device)}]
