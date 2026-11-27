"""Publish a new local HF checkpoint from the exact acknowledged resident patch."""

from atlas_runtime.contract.generated import schema_id

operation_effect = "write"
operation_ports = {
    "inputs": {"patch": {"schema": schema_id("cooperative_patch"), "required": True}},
}
operation_required = ["source", "destination", "fingerprint_chunk_bytes"]
operation_port_gap = "The export receipt is in done.checkpoint and has no standalone typed output."


def op_export_weight_patch(worker, req):
    from atlas_runtime.checkpoint_patch import export
    from atlas_runtime.cooperative_study import integer

    result = export(
        worker,
        req["source"],
        req["destination"],
        req["patch"],
        integer(req["fingerprint_chunk_bytes"], 1, "fingerprint_chunk_bytes"),
    )
    return [
        {
            "done": {
                "checkpoint": result,
                "n_rows": len(result["changed_parameters"]),
                "n_forward": 0,
                "device": worker.device,
                "n_skipped": 0,
                "n_errors": 0,
            }
        }
    ]
