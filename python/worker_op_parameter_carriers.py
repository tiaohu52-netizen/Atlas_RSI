"""Measure both causal uses of tied vocabulary coordinates and test a fitted response specimen."""

operation_description = "测量绑定词表坐标的两种因果用途（输入侧与输出侧），并在冻结父状态上跑标记、绑定、独立三组物理权重试验。"
operation_when_not = "它要独占模型工作区（驻留会话激活时报错）并真的改权重做试验；只想换权重而不要因果测量时用 param_edit。"

operation_effect = "mutate"
operation_required = ["model", "edit", "panels", "positions", "focus_positions", "panel_documents",
                      "position_offset", "vocab_chunk", "logit_tolerance", "seed",
                      "fingerprint_chunk_bytes", "tile_elements", "recursion"]
operation_goals = [
   "测量绑定词表坐标的两种因果用途并检验拟合响应样本", "参数载体研究", "measure both causal uses of tied vocabulary coordinates",
   "test a fitted response specimen on parameter carriers", "词表参数载体"]
operation_port_gap = "Runs tagged, tied and independent physical weight trials on a frozen parent. The study report is JSON."



def op_parameter_carriers(worker,req):
    from atlas_runtime.parameter_carriers import study
    from atlas_runtime.parameter_edit import ParameterEditRestoreError
    if getattr(worker,"_live_generation",None) is not None:
        raise ValueError("use an independent Worker or finish the active live session")
    try:
        result=study(worker.load(req["model"]),req,worker.device)
    except ParameterEditRestoreError:
        worker.unload(req["model"])
        raise
    return [{"done":{"output":{"schema":"application/json","value":result},
                     "device":worker.device,"n_forward":result["forward_calls"]}}]
