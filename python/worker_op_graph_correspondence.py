"""Measure matching inputs and weight substitutions on a resident model and an ONNX reference graph."""

operation_description = "把驻留模型与一份 ONNX 参考图对齐着跑，量输入匹配与权重替换的差别。"
operation_when_not = "它需要驻留模型与 ONNX 图两边的输入和权重映射齐备；驻留生成会话开着时不能跑；报告只描述这次对齐执行，不等于图等价证明。"

operation_effect = "read"
operation_required = ["model", "graph", "axes", "points", "cases", "parameter_map", "input_map",
                      "tile_elements", "output_tolerance", "effect_tolerance", "output_path", "graph_output"]
operation_goals = [
   "对齐驻留模型与 ONNX 参考图的输入与权重替换", "图对应一致性测量", "compare a resident model against an ONNX reference graph",
   "graph correspondence report with output and effect tolerances", "模型与 ONNX 图对应"]
operation_port_gap = "The report describes aligned executions on the submitted graph, weights and coordinate bindings."


def op_graph_correspondence(worker, req):
    from atlas_runtime.graph_correspondence import compare
    from atlas_runtime.parameter_edit import ParameterEditRestoreError
    if getattr(worker, "_live_generation", None) is not None:
        raise ValueError("close or use the active generation session before comparing graph states")
    model=req["model"]
    loaded=worker.load(model)
    try:
        result=compare(loaded,req,worker.device)
    except ParameterEditRestoreError:
        worker.unload(model)
        raise
    return [{"done":{"output":{"schema":"application/json","value":result},"n_forward":result["native_forwards"],
                     "device":worker.device}}]
