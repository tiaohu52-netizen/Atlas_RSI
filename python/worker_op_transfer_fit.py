"""Measure the physical gradients and paired response of a frozen edit on development documents."""
from atlas_runtime.transfer_study_contracts import FIT_READINGS
from worker_contracts import typed_output

operation_effect = "read"
operation_ports = {"output": FIT_READINGS}
operation_request = {"output_contract": FIT_READINGS}
operation_required = ["model", "fit", "legacy", "fingerprint_chunk_bytes", "max_coordinates", "microbatch", "tile_elements"]


def op_transfer_fit(worker,req):
    from atlas_runtime.transfer_fit import acquire
    from atlas_runtime.parameter_edit import ParameterEditRestoreError
    typed_output(req,None,FIT_READINGS)
    if getattr(worker,"_live_generation",None) is not None:
        raise ValueError("finish the active token session before a standalone transfer study")
    spec = req["model"]
    loaded = worker.load(spec)
    try:
        result = acquire(loaded,req,worker.device)
    except ParameterEditRestoreError:
        worker.unload(spec)
        raise
    return [{"done":dict(output=typed_output(req,result,FIT_READINGS),
                         device=worker.device,n_forward=result["forward_calls"])}]
