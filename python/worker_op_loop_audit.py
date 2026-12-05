"""Measure a frozen loop policy on a held-out panel."""

from atlas_runtime.contract.generated import schema_id

operation_description = "在留出面板上审计冻结的循环策略，比较 stock、builtin、expanded 三套程序并按正确率增益与新增失败数给阈值判定。"
operation_when_not = "审计必须用冻结策略（decision 为 frozen_before_audit 且摘要自洽）与全新的审计样例，样例与开发集重叠、模型或执行计划变更都会报错；它不产生新策略，策略拟合用 loop_policy。"

operation_effect = "read"
operation_ports = {
    "inputs": {"policy": {"schema": schema_id("loop_policy"), "required": True}},
    "output": schema_id("loop_policy_audit"),
}
operation_goals = [
   "在留出面板上测量冻结的循环策略", "循环策略审计", "measure a frozen loop policy on a held out panel",
   "loop policy audit with correctness gain thresholds", "循环策略留出审计"]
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
