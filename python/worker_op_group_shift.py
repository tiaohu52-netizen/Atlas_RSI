"""Compute a caller-defined distribution shift over paired group readings with no model load."""

from atlas_runtime.group_shift import GROUP_SHIFT_SCHEMA, group_shift
from atlas_runtime.loss_panel import CONTRAST_SCHEMA
from worker_contracts import typed_output

operation_effect = "pure"
operation_required = ["prior", "radius_nats"]
operation_ports = {"inputs": {"changes": {"schema": CONTRAST_SCHEMA, "required": True}}, "output": GROUP_SHIFT_SCHEMA}
operation_request = {"output_contract": GROUP_SHIFT_SCHEMA}


def op_group_shift(worker, req):
    changes = req["changes"]
    if isinstance(changes, dict) and changes.get("schema") == CONTRAST_SCHEMA:
        changes = changes.get("changes")
        if not isinstance(changes, dict):
            raise ValueError("a material loss contrast must carry named changes")
    result = group_shift(changes, req["prior"], req["radius_nats"])
    return [{"done": {"output": typed_output(req, result, GROUP_SHIFT_SCHEMA), "n_forward": 0, "device": "cpu"}}]
