"""Read a physical source intervention or transport its observed output-row function to a new model."""
from atlas_runtime.transfer_study_contracts import READOUT_REPLAY, READOUT_ROLES, READOUT_SOURCE, READOUT_TARGET
from worker_contracts import typed_output

operation_effect = "read"
operation_ports = {"inputs": {"source_signature": {"schema": READOUT_SOURCE, "required": True}}, "output": READOUT_TARGET}
operation_request = {"phase": "target", "output_contract": READOUT_TARGET}
operation_required = ["model", "anchors", "tokenizer", "max_control_error", "fingerprint_chunk_bytes", "min_fit_anchors",
                      "ridge_fraction", "shuffle_seed", "tile_elements"]
operation_port_gap = "The catalogue exposes target fitting. Explicit source, roles and replay have separate output contracts."


def op_transport_readout(worker, req):
    from atlas_runtime.parameter_edit import ParameterEditRestoreError
    from atlas_runtime.transport_readout import read_source
    from atlas_runtime.transport_readout_fit import fit_target, replay
    from atlas_runtime.transport_input_role import measure
    if getattr(worker,"_live_generation",None) is not None:
        raise ValueError("finish the active generation session before measuring a transport")
    phases={"source":(read_source,READOUT_SOURCE),"target":(fit_target,READOUT_TARGET),
            "roles":(measure,READOUT_ROLES),"replay":(replay,READOUT_REPLAY)}
    run,schema=phases[req["phase"]]
    typed_output(req,None,schema)
    spec=req["model"]
    loads=worker.load_counts.copy()
    loaded=worker.load(spec)
    calls=0
    def count(*args):
        nonlocal calls
        calls+=1
    hook=loaded.model.register_forward_pre_hook(count)
    try:
        result=run(loaded,req,worker.device)
    except ParameterEditRestoreError:
        worker.unload(spec)
        raise
    finally:
        hook.remove()
    result["model_load_counts"]={k:v-loads[k] for k,v in worker.load_counts.items()}
    result["root_forwards"]=calls
    result["physical_calls"]=calls+result["backbone_calls"]
    return [{"done":dict(output=typed_output(req,result,schema),n_forward=result["physical_calls"],device=worker.device)}]
