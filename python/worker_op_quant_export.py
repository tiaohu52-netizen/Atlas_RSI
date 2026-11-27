"""Write the mixed-precision checkpoint with certified int8 expressions as tensors."""

from atlas_runtime.contract.generated import schema_id

operation_effect = "write"
operation_ports = {"output": schema_id("loop_efficiency")}
operation_required = ["study", "protocol", "adopt_report"]
operation_port_gap = "adopt_report must have action=quant_adopt plus matching parent, program and groups."


def op_quant_export(worker, req, emit_observation=None):
    from atlas_runtime.loop_compaction_study import read_artifact
    from atlas_runtime.quant_export import export

    adopt = read_artifact(req["adopt_report"])
    r = export(worker, req["study"], req["protocol"], adopt, evidence_path=req.get("adopt_report_path"))
    return [
        {
            "done": {
                "output": {"schema": r["schema"], "value": r},
                "device": worker.device,
                "n_forward": 0,
                "n_rows": r["evidence"]["manifest"]["tensors"],
                "n_errors": 0,
                "n_skipped": 0,
            }
        }
    ]
