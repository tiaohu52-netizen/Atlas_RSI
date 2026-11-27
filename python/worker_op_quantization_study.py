"""Compare supplied hard integer readouts on a selection panel or a reserved panel."""

from worker_protocol import schema_id

SELECTION_SCHEMA = schema_id("quantization_selection")
AUDIT_SCHEMA = schema_id("quantization_audit")
operation_effect = "read"
operation_required = ["manifest", "panel"]
operation_port_gap = "The legacy result varies by panel. Select a mode to bind a typed freeze or audit result."
operation_modes = {
    "select": {
        "request": {"mode": "select"},
        "ports": {"output": SELECTION_SCHEMA},
        "required": operation_required,
        "effect": operation_effect,
    },
    "audit": {
        "request": {"mode": "audit"},
        "ports": {
            "inputs": {"selection": {"schema": SELECTION_SCHEMA, "required": True}},
            "output": AUDIT_SCHEMA,
        },
        "required": operation_required,
        "effect": operation_effect,
    },
}


def op_quantization_study(worker, req):
    from atlas_runtime.quantization_study import measure

    mode = req.get("mode")
    schema = "application/json"
    if mode is None:
        report = measure(req)
    else:
        if mode not in ("select", "audit"):
            raise ValueError("quantization_study mode must be select or audit")
        if "frozen" in req:
            raise ValueError("explicit quantization modes do not accept a raw frozen selection")
        if mode == "audit":
            selection = req.get("selection")
            if (not isinstance(selection, dict) or selection.get("schema") != SELECTION_SCHEMA
                    or not isinstance(selection.get("freeze"), dict)):
                raise ValueError("audit requires a typed quantization selection")
            req = dict(req, frozen=selection["freeze"])
        report = measure(req, expected_selection=mode == "select")
        schema = operation_modes[mode]["ports"]["output"]
        report = {"schema": schema, **report}
    return [{"done": {"output": {"schema": schema, "value": report},
                      "device": "cpu", "n_forward": report["head_calls"]}}]
