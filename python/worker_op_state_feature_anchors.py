"""Read pre-target features on text anchors, or freeze a target-to-source scale map."""
from atlas_runtime.state_study_contracts import FEATURE_CALIBRATION, FEATURE_OBSERVATION
from worker_contracts import typed_output

operation_effect = "pure"
operation_ports = {"inputs": {"source": {"schema": FEATURE_OBSERVATION, "required": True},
                             "target": {"schema": FEATURE_OBSERVATION, "required": True}},
                   "output": FEATURE_CALIBRATION}
operation_request = {"phase": "calibrate", "output_contract": FEATURE_CALIBRATION}
operation_required = ["knots"]
operation_port_gap = "The catalogue exposes calibration. Explicit observe reads a checkpoint and returns a different artifact."


def op_state_feature_anchors(worker,req):
    from atlas_runtime.state_feature_transport import observe,calibrate
    from atlas_runtime.parameter_edit import ParameterEditRestoreError
    if req["phase"]=="calibrate":
        schema=FEATURE_CALIBRATION
        typed_output(req,None,schema)
        value=calibrate(req["source"],req["target"],req["knots"])
        forwards=0
    elif req["phase"]=="observe":
        schema=FEATURE_OBSERVATION
        typed_output(req,None,schema)
        if getattr(worker,"_live_generation",None) is not None:
            raise ValueError("close the active live session before a separate anchor study")
        model=req["model"]
        before=worker.load_counts.copy()
        loaded=worker.load(model)
        calls=0
        def count(*args):
            nonlocal calls
            calls+=1
        hook=loaded.model.register_forward_pre_hook(count)
        try:value=observe(loaded,req,worker.device)
        except ParameterEditRestoreError:
            worker.unload(model)
            raise
        finally:hook.remove()
        value["root_calls"]=calls
        value["load_counts"]={k:v-before[k] for k,v in worker.load_counts.items()}
        forwards=calls+value["backbone_calls"]
    else:raise ValueError("expected observe or calibrate")
    if "output_contract" in req:
        value["schema"]=schema
    return [{"done":{"output":typed_output(req,value,schema),"device":worker.device,"n_forward":forwards}}]
