"""Construct matched-size gradient ablations on the same frozen model."""
from atlas_runtime.transfer_study_contracts import ABLATIONS, DIRECTION, FIT_READINGS
from worker_contracts import typed_output

operation_effect = "read"
operation_ports = {"inputs": {"frozen": {"schema": DIRECTION, "required": True},
                             "fit_readings": {"schema": FIT_READINGS, "required": True}}, "output": ABLATIONS}
operation_request = {"output_contract": ABLATIONS}
operation_required = ["model", "fingerprint_chunk_bytes", "gradient_groups", "region", "solver_iterations", "tile_elements"]


def op_transfer_ablation(worker,req):
    from atlas_runtime.parameter_edit import ParameterEditRestoreError
    from atlas_runtime.transfer_ablation import ablate
    typed_output(req,None,ABLATIONS)
    if getattr(worker,"_live_generation",None) is not None:
        raise ValueError("finish the active token session before the gradient controls")
    spec=req["model"]
    try:
        result=ablate(worker.load(spec),req)
    except ParameterEditRestoreError:
        worker.unload(spec)
        raise
    return [{"done":dict(output=typed_output(req,result,ABLATIONS),device=worker.device,n_forward=0)}]
