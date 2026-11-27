"""Read actual parent states, choose each dose before the outgoing token and restore the physical parent."""
from atlas_runtime.state_study_contracts import FEATURE_CALIBRATION, POLICY_EXECUTION, POLICY_FIT
from worker_contracts import typed_output

operation_effect = "read"
operation_ports = {"inputs": {"policy": {"schema": POLICY_FIT, "required": True},
                             "feature_map": {"schema": FEATURE_CALIBRATION, "required": False}},
                   "output": POLICY_EXECUTION}
operation_request = {"output_contract": POLICY_EXECUTION}
operation_required = ["model", "edit", "steps", "fingerprint_chunk_bytes", "tile_elements", "sequence_block", "vocab_block"]


def op_state_policy_execute(worker,req):
    from atlas_runtime.state_policy_execute import execute
    from atlas_runtime.parameter_edit import ParameterEditRestoreError
    typed_output(req,None,POLICY_EXECUTION)
    if getattr(worker,"_live_generation",None) is not None:raise ValueError("use a separate resident worker for independent prefix trials")
    spec=req["model"];loaded=worker.load(spec)
    try:r=execute(loaded,req,worker.device)
    except ParameterEditRestoreError:
        worker.unload(spec)
        raise
    done={"output":typed_output(req,r,POLICY_EXECUTION),"device":worker.device}
    if req.get("output_contract") == POLICY_EXECUTION:
        done["n_forward"]=r["native_output_forwards"]+r["sensor_backbone_forwards"]
    return [{"done":done}]
