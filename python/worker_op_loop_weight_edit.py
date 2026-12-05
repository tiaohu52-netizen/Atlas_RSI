"""Use the trajectory of the resident model itself as the target of a physical weight edit."""

from atlas_runtime.contract.generated import schema_id

operation_description = "用驻留模型自身的轨迹作为物理权重编辑的目标。"
operation_when_not = "没有驻留会话或没有匹配轨迹时不要用；确定性权重编辑用 param_edit。"

operation_effect = "mutate"
operation_ports = {"output": schema_id("loop_weight_edit")}
operation_goals = [
   "用常驻模型自身轨迹作为物理权重改写的目标", "循环轨迹引导的权重编辑", "edit weights toward the resident model's own trajectory",
   "loop weight edit with checkpoint commit", "轨迹引导权重编辑"]
operation_required = ["id", "study"]


def op_loop_weight_edit(worker, req, emit_observation=None):
    from atlas_runtime.loop_weight_edit import run

    def progress(index, event):
        if emit_observation:
            meta = {"selected": event["selected"], "trials": len(event["trials"])}
            if "checkpoint" in event:
                meta.update(checkpoint=event["checkpoint"], active_regions=event["active_regions"])
            if "gate" in event:
                meta["gate_first_gap"] = event["gate"]["child"]["first_gap"]
                meta["gate_max_final_drift"] = event["gate"]["child"]["max_final_drift"]
            emit_observation(
                {
                    "observe": {
                        "node": "loop_weight_edit.round",
                        "status": "ok",
                        "value": index,
                        "unit": "round",
                        "sample_count": index,
                        "meta": meta,
                    }
                }
            )

    result = run(worker, req, progress)
    schema = schema_id("loop_weight_edit")
    return [
        {
            "done": {
                "output": {"schema": schema, "value": {"schema": schema, **result}},
                "device": worker.device,
                "n_rows": len(result["contexts"]),
                "n_forward": result["forwards"],
                "n_errors": 0,
                "n_skipped": 0,
            }
        }
    ]
