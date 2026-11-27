"""Measure parent internal states and physical action responses for complete documents."""
from atlas_runtime.state_study_contracts import RESPONSE_BANK
from worker_contracts import typed_output

operation_effect = "write"
operation_ports = {"output": RESPONSE_BANK}
operation_request = {"output_contract": RESPONSE_BANK}
operation_required = ["model", "edit", "documents", "bank_path", "amplitudes", "sequence_block", "vocab_block",
                      "tile_elements", "fingerprint_chunk_bytes", "control_sequences", "control_max_abs_nll_error"]


def op_state_response_bank(worker,req):
    from atlas_runtime.state_response_bank import measure
    from atlas_runtime.parameter_edit import ParameterEditRestoreError
    typed_output(req,None,RESPONSE_BANK)
    if getattr(worker,"_live_generation",None) is not None:raise ValueError("use the resident generation boundary")
    spec=req["model"];before=dict(worker.load_counts)
    loaded=worker.load(spec)
    try:result=measure(loaded,req,worker.device)
    except ParameterEditRestoreError:
        worker.unload(spec)
        raise
    ledger=result["resources"]
    ledger["load_counts"]={k:v-before[k] for k,v in worker.load_counts.items()}
    if "output_contract" in req:
        result["schema"]=RESPONSE_BANK
    return [{"done":dict(output=typed_output(req,result,RESPONSE_BANK),device=worker.device,
                         n_forward=sum(ledger[k] for k in ("backbone_forwards","native_control_forwards","discovery_forwards")))}]
