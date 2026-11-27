"""Measure matching inputs and weight substitutions on a resident model and an ONNX reference graph."""

operation_effect = "read"
operation_required = ["model", "graph", "axes", "points", "cases", "parameter_map", "input_map",
                      "tile_elements", "output_tolerance", "effect_tolerance", "output_path", "graph_output"]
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
