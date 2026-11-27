"""Measure a frozen loop policy on a held-out panel."""

from atlas_runtime.contract.generated import schema_id

operation_effect = "read"
operation_ports = {
    "inputs": {"policy": {"schema": schema_id("loop_policy"), "required": True}},
    "output": schema_id("loop_policy_audit"),
}
operation_required = [
    "model", "cases", "calibration", "compile_measured_helper",
    "min_correct_gain", "max_new_failures",
]


def op_loop_audit(worker, req, emit_observation=None):
    from atlas_runtime.loop_audit import audit

    result = audit(worker, req, emit_observation)
    return [
        {
            "done": {
                "output": {"schema": result["schema"], "value": result},
                "n_rows": len(result["rows"]),
                "n_forward": result["n_forward"],
                "n_errors": 0,
                "n_skipped": 0,
                "device": worker.device,
            }
        }
    ]
