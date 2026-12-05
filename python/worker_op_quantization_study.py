"""Compare supplied hard integer readouts on a selection panel or a reserved panel."""

from worker_protocol import schema_id

SELECTION_SCHEMA = schema_id("quantization_selection")
AUDIT_SCHEMA = schema_id("quantization_audit")
operation_description = "在选择面板或保留面板上比较硬整型读出：select 模式冻结一次选择，audit 模式拿冻结选择在后续面板上打分。"
operation_when_not = "audit 必须带与该 manifest 摘要一致的冻结选择，面板里混入训练或选择序列直接报错，显式模式也不接受原始 frozen 字段；它只做读出的选择与审计，不改权重也不跑部署计时。"

operation_effect = "read"
operation_required = ["manifest", "panel"]
operation_goals = [
   "在选择面板或保留面板上比较硬整型读出", "量化选择与审计", "compare hard integer readouts on a selection panel",
   "freeze or audit a quantization selection", "硬整型读出选择与审计"]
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
