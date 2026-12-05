"""Induce or independently test physical edits under changes in the material mixture."""

operation_description = "在材料混合变化下拟合物理改写策略（fit），或用独立 bank 与冻结报告的路径加 SHA-256 独立审计（audit）。"
operation_when_not = "fit 要求每个材料每份切分至少两篇文档、扩展深度为正且最坏组权重落在 0 到 1 之间；audit 的 bank 不能与开发文档重叠，checkpoint 与改写摘要在选定后也不能变。"

operation_effect = "read"
operation_required = ["operation", "banks", "materials"]
operation_goals = [
   "在材料混合变化下归纳或独立检验物理改写", "材料鲁棒策略拟合与审计", "fit or audit physical edits under material mixture change",
   "material robustness policy fit and independent audit", "材料鲁棒策略"]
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
