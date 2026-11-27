"""Find and measure candidate counterfactuals in one physical model using frozen upstream results."""
from atlas_runtime.transfer_study_contracts import DIRECTION, FIT_READINGS
from worker_contracts import typed_output

operation_effect = "read"
operation_ports = {"inputs": {"fit_readings": {"schema": FIT_READINGS, "required": True}}, "output": DIRECTION}
operation_request = {"output_contract": DIRECTION}
operation_required = ["model", "domains", "fingerprint_chunk_bytes", "fit", "handoff", "legacy", "microbatch", "selection",
                      "tile_elements", "recursion", "scales", "shortlist", "solver_iterations"]


def op_transfer_direction(worker,req):
    from atlas_runtime.transfer_directions import solve
    from atlas_runtime.parameter_edit import ParameterEditRestoreError
    typed_output(req,None,DIRECTION)
    if getattr(worker,"_live_generation",None) is not None:
        raise ValueError("finish the active token session before a standalone transfer study")
    spec=req["model"]
    loaded=worker.load(spec)
    try:
        value=solve(loaded,req,worker.device)
    except ParameterEditRestoreError:
        worker.unload(spec)
        raise
    return [{"done":dict(output=typed_output(req,value,DIRECTION),device=worker.device,
                         n_forward=value["forward_calls"])}]
