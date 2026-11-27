"""Induce or independently test physical edits under changes in the material mixture."""

operation_effect = "read"
operation_required = ["operation", "banks", "materials"]
operation_port_gap = "Fit selects a policy from development banks. Audit accepts a distinct bank and a path plus SHA-256 for the frozen fit report."


def op_material_robust_policy(worker, req):
    from atlas_runtime.material_robust_policy import learn
    if req["operation"] == "fit":
        output = learn(req)
    elif req["operation"] == "audit":
        from atlas_runtime.material_robust_audit import assess
        output = assess(req)
    else:
        raise ValueError("operation must be fit or audit")
    return [{"done": {"output": {"schema": "application/json", "value": output}, "n_forward": 0, "device": "cpu"}}]
