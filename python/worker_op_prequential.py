"""Fold external per-event expert losses without loading a model."""

from atlas_runtime.loss_panel import PANEL_SCHEMA
from atlas_runtime.prequential import REPORT_SCHEMA, event_losses, update
from worker_contracts import typed_output

operation_effect = "pure"
operation_ports = {
    "inputs": {"events": {"schema": PANEL_SCHEMA, "required": True}},
    "output": REPORT_SCHEMA,
}
operation_request = {"output_contract": REPORT_SCHEMA}
operation_required = ["events"]


def op_prequential(worker, req):
    output = typed_output(req, None, REPORT_SCHEMA)
    state = req.get("state")
    result = None
    for losses in event_losses(req["events"]):
        result = update(losses, prior=req.get("prior") if state is None else None, state=state)
        state = result["state"]
    if result is None:
        raise ValueError("at least one event is needed")
    output["value"] = result
    return [{"done":{"output":output,"device":"cpu","n_forward":0}}]
