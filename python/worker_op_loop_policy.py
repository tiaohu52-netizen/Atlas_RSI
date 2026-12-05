"""Fit a frozen loop policy from previously measured development cases."""

from atlas_runtime.contract.generated import schema_id
from worker_contracts import required_port

operation_description = "从已测的开发观测与 RSI 跳跃清单拟合冻结的循环策略，给出 builtin 与 expanded 两套程序及其摘要。"
operation_when_not = "观测必须是 loop_capture 类型、跳跃必须是 rsi_jump 类型，rounds 至少为 1 且锚点损失上限有限非负；留出集审计不在这里做。"

operation_effect = "read"
operation_ports = {
    "inputs": {
        "observations": required_port("loop_capture"),
        "jump": required_port("rsi_jump"),
    },
    "output": schema_id("loop_policy"),
}
operation_goals = [
   "从已测开发样例拟合冻结的循环策略", "循环策略拟合", "fit a frozen loop policy from measured development cases",
   "loop policy fit with anchor loss limit", "循环策略的拟合与冻结"]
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
