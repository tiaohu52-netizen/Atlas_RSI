"""Compare learned token-row assignments, feature directions and consistent relabelings."""

operation_effect = "read"
operation_required = ["model", "panel", "edit", "row_seed", "feature_seed", "microbatch",
                      "fingerprint_chunk_bytes", "tile_elements"]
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
