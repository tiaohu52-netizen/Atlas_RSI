"""Inspect the hidden response of a frozen physical edit at every actual layer visit."""

from atlas_runtime.contract.generated import schema_id

operation_description = "在每一次真实的层访问上检查冻结物理改写的隐藏响应，给出每个上下文的访问次数与读数。"
operation_when_not = "它要一个冻结的物理改写与对应的 study（id 与 study 必填），study 的上下文必须全部标为 audit 的冻结面板、身份与文档互不相同；只关心最终输出差异时不用它。"

operation_effect = "read"
operation_ports = {"output": schema_id("loop_footprint")}
operation_goals = [
   "在每次真实层访问上检查冻结物理改写的隐藏响应", "循环改写足迹", "inspect a frozen physical edit response at every layer visit",
   "loop footprint over actual physical visits", "物理改写层访问足迹"]
operation_required = ["id", "study"]


def op_loop_footprint(worker, req, emit_observation=None):
    from atlas_runtime.loop_footprint import run

    def progress(index, row, visits, reading):
        emit_observation(
            {
                "observe": {
                    "node": "loop_footprint.window",
                    "status": "ok",
                    "value": index,
                    "unit": "window",
                    "sample_count": index,
                    "meta": {
                        "case_id": row["id"],
                        "input_tokens": len(row["ids"]),
                        "physical_visits": visits,
                        **reading,
                    },
                }
            }
        )

    result = run(worker, req, progress if emit_observation else None)
    return [
        {
            "done": {
                "output": {"schema": result["schema"], "value": result},
                "n_rows": len(result["contexts"]),
                "n_forward": result["forwards"],
                "n_errors": 0,
                "n_skipped": 0,
                "device": worker.device,
            }
        }
    ]
