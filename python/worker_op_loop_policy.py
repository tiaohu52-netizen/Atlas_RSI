"""Fit a frozen loop policy from previously measured development cases."""

from atlas_runtime.contract.generated import schema_id
from worker_contracts import required_port

operation_effect = "read"
operation_ports = {
    "inputs": {
        "observations": required_port("loop_capture"),
        "jump": required_port("rsi_jump"),
    },
    "output": schema_id("loop_policy"),
}
operation_required = ["rounds", "anchor_loss_limit"]


def op_loop_policy(worker, req):
    from atlas_runtime.loop_policy import fit_policy

    receipts = []
    out = fit_policy(
        req["observations"], req["jump"], req["rounds"], req["anchor_loss_limit"], receipts
    )
    return [
        {
            "done": {
                "output": {"schema": out["schema"], "value": out},
                "native_receipts": receipts,
                "n_rows": 1,
                "n_forward": 0,
                "n_errors": 0,
                "n_skipped": 0,
                "device": "cpu",
            }
        }
    ]
