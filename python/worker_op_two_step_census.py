"""Enumerate the full joint law for two successive tokens before and after a physical edit."""
from worker_contracts import typed_output
from worker_protocol import schema_id

SCHEMA = schema_id("two_step_census")
operation_effect = "write"
operation_ports = {"output": SCHEMA}
operation_request = {"output_contract": SCHEMA}
operation_required = ["model", "prefix", "first_token_batch", "single_row_controls", "edit", "fingerprint_chunk_bytes", "tile_elements"]
operation_port_gap = "The optional integrals_path writes a separate per-first-token NPZ artifact."

def op_two_step_census(worker, req):
    from atlas_runtime.continuation_census import census
    from atlas_runtime.parameter_edit import ParameterEditRestoreError
    if getattr(worker, "_live_generation", None) is not None:
        raise ValueError("physical trials need an independent Worker")
    typed_output(req,None,SCHEMA)
    spec=req["model"]
    try:
        result=census(worker.load(spec),req,worker.device)
    except ParameterEditRestoreError:
        worker.unload(spec)
        raise
    return [{"done":{"output":typed_output(req,result,SCHEMA),
                     "n_forward":result["model_forward_calls"],"device":worker.device}}]
