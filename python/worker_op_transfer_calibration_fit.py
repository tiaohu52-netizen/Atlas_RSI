"""Discover a vocabulary readout and accumulate local curvature and uncertainty by document."""
from atlas_runtime.transfer_study_contracts import CALIBRATION_FIT
from worker_contracts import typed_output

operation_effect = "read"
operation_ports = {"output": CALIBRATION_FIT}
operation_request = {"output_contract": CALIBRATION_FIT}
operation_required = ["model", "fit", "token_rows", "microbatch", "fingerprint_chunk_bytes", "expected_parent_sha256",
                      "max_readout_error", "ridge_fraction"]


def op_transfer_calibration_fit(worker,req):
    import torch
    from collections import Counter
    from atlas_runtime.parameter_edit import ParameterEditRestoreError
    from atlas_runtime.transfer_fit import fixed_parent
    from atlas_runtime.transfer_gradients import PanelReader,read_panel
    from atlas_runtime.transfer_readout import discover,documents,Readout

    typed_output(req,None,CALIBRATION_FIT)
    if getattr(worker,"_live_generation",None) is not None:raise ValueError("use a standalone model workspace")
    spec=req["model"]; loaded=worker.load(spec)
    rows,receipt=read_panel(req["fit"]);docs=documents(rows)
    count=Counter(t for seq in docs.values() for t in seq[1:])
    if type(req["token_rows"]) is not int or req["token_rows"]<1:raise ValueError("choose a positive token row count")
    frequent=sorted(count,key=lambda t:(-count[t],t))[:req["token_rows"]]
    reader=PanelReader(loaded.model,worker.device,req["microbatch"])
    try:
        with fixed_parent(loaded,req["fingerprint_chunk_bytes"],req["expected_parent_sha256"]) as parent,torch.no_grad():
            binding=discover(loaded.model,reader,rows[0]["prefix"])
            readout=Readout(loaded.model,reader,binding,frequent)
            readout.claim_tolerance=req["max_readout_error"]
            stats,tokens,constant=readout.fit(docs,rows)
            basis=readout.directions(stats,constant,len(docs),req)
            arms={name:{k:(v.tolist() if torch.is_tensor(v) else v) for k,v in arm.items()} for name,arm in basis.items()}
    except ParameterEditRestoreError:
        worker.unload(spec);raise
    result=dict(parent_sha256=parent,fit_receipt=receipt,fit_documents=sorted(docs),
                source_positions=len(rows),dense_positions=tokens,binding=binding,target_ids=frequent,
                readout_max_error=readout.max_error,max_readout_error=req["max_readout_error"],basis=arms,
                scalar_curvature={name:{k:s[k] for k in ("temp_first","temp_second")} for name,s in stats.items()},
                forward_calls=reader.calls,peak_returned_scores=reader.peak_scores)
    return [{"done":dict(output=typed_output(req,result,CALIBRATION_FIT),device=worker.device,n_forward=reader.calls)}]
