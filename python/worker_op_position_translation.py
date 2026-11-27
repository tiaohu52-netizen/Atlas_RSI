"""Measure causal positional-coordinate translations on a fixed external reference panel."""

operation_effect = "mutate"
operation_required = ["model", "panel", "position_offsets", "control_tolerance", "microbatch", "edit",
                      "fingerprint_chunk_bytes", "tile_elements"]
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
