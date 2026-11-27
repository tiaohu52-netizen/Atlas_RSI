"""Measure both causal uses of tied vocabulary coordinates and test a fitted response specimen."""

operation_effect = "mutate"
operation_required = ["model", "edit", "panels", "positions", "focus_positions", "panel_documents",
                      "position_offset", "vocab_chunk", "logit_tolerance", "seed",
                      "fingerprint_chunk_bytes", "tile_elements", "recursion"]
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
