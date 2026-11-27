"""Evaluate recursive output-level interventions and freeze one direction on independent selection documents."""
from atlas_runtime.transfer_study_contracts import CALIBRATION, CALIBRATION_FIT
from worker_contracts import typed_output

operation_effect = "read"
operation_ports = {"inputs": {"fit_readings": {"schema": CALIBRATION_FIT, "required": True}}, "output": CALIBRATION}
operation_request = {"output_contract": CALIBRATION}
operation_required = ["model", "fit", "selection", "fingerprint_chunk_bytes", "folds", "microbatch", "se_multiple",
                      "tile_elements", "probe_docs", "probe_seed", "recursion", "scales", "shortlist"]


def op_transfer_calibration(worker,req):
    from atlas_runtime.parameter_edit import ParameterEditRestoreError
    from atlas_runtime.transfer_calibration import solve
    typed_output(req,None,CALIBRATION)
    if getattr(worker,"_live_generation",None) is not None:raise ValueError("use a standalone model workspace")
    try:
        result=solve(worker.load(req["model"]),req,worker.device)
    except ParameterEditRestoreError:
        worker.unload(req["model"]);raise
    return [{"done":dict(output=typed_output(req,result,CALIBRATION),device=worker.device,n_forward=result["forward_calls"])}]
