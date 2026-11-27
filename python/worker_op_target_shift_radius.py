"""Return a worst external-target law and its smallest sign-reversing shift."""
from worker_contracts import typed_output
from atlas_runtime.loss_panel import CONTRAST_SCHEMA
from worker_protocol import schema_id

SCHEMA = schema_id("target_shift_radius")
operation_effect = "pure"
operation_ports = {"inputs":{"loss_changes":{"schema":CONTRAST_SCHEMA,"required":True}}, "output": SCHEMA}
operation_request = {"output_contract": SCHEMA}
operation_required = ["loss_changes", "reference_weights"]
operation_port_gap = "A measured material contrast uses named reference weights. Direct requests also accept indexed costs or paired aligned logits."

def op_target_shift_radius(worker, req):
    from atlas_runtime.target_shift_radius import measure
    return [{"done": {"output": typed_output(req,measure(req),SCHEMA), "n_forward":0, "device":"cpu"}}]
