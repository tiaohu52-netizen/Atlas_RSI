"""Decompose a measured detector-bias edit into context-dependent activation and physical output-column writes."""

operation_effect = "mutate"
operation_required = ["model", "edit", "panels", "control_tolerance", "fingerprint_chunk_bytes", "tile_elements"]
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
