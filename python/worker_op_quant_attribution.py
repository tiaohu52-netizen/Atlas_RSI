"""Per-group quantization attribution arms and their comparisons."""

from atlas_runtime.quant_attribution_contract import ARM_SCHEMA, COMPARISON_SCHEMA

from worker_contracts import typed_output


ARM_ACTION = "quant_attribution_arm"
COMPARE_ACTION = "quant_attribution_compare"

operation_description = "按分组做量化归因：每个臂在自己的进程里只挂声明的那一组张量，与同权重 BF16 父臂在相同冻结 token 上比 NLL、图解码时延和该组实际常驻字节；也能对两份臂报告做离线分组对比。"
operation_when_not = "归因臂要求有可用的 checkpoint 声明、挂载模式能匹到张量且执行程序对得上，任何一样不满足都直接报错；compare 臂要一份分组臂报告加一份不同的 BF16 参考报告，且两份协议一致；整场部署口径的实驻字节与时延用 quant_deploy。"

operation_required = ["action", "protocol"]
operation_goals = [
   "按分组做量化归因臂测量与离线对比", "量化归因", "run per group quantization attribution arms",
   "compare quantization attribution groups offline", "量化分组归因"]
operation_port_gap = "The legacy request varies by action. Select a mode for a typed arm or comparison."
operation_modes = {
    "arm": {
        "request": {"action": ARM_ACTION, "output_contract": ARM_SCHEMA},
        "required": ["study", "protocol"],
        "ports": {"inputs": {}, "output": ARM_SCHEMA},
        "effect": "mutate",
    },
    "compare": {
        "request": {"action": COMPARE_ACTION, "output_contract": COMPARISON_SCHEMA},
        "required": ["protocol", "group"],
        "ports": {
            "inputs": {
                "arm_report": {"schema": ARM_SCHEMA, "required": True},
                "reference_report": {"schema": ARM_SCHEMA, "required": True},
            },
            "output": COMPARISON_SCHEMA,
        },
        "effect": "read",
    },
}


def op_quant_attribution(worker, req, emit_observation=None):
    action = req["action"]
    if action == ARM_ACTION:
        output = typed_output(req, None, ARM_SCHEMA)
        from atlas_runtime.loop_reference import read_external_rows
        from atlas_runtime.quant_attribution import arm_study

        def progress(i, info):
            emit_observation(
                {
                    "observe": {
                        "node": "quant_attribution." + str(info.get("arm", "load")),
                        "status": "ok",
                        "value": i,
                        "unit": "case",
                        "sample_count": info.get("source_units", i),
                        "meta": info,
                    }
                }
            )

        raw, protocol = req["study"], req["protocol"]
        cases = read_external_rows(raw["reference_corpus"], raw["sources"])
        r = arm_study(worker, raw, cases, protocol, progress if emit_observation else None)
        forwards = r["resources"]["decoder_forwards"]
    elif action == COMPARE_ACTION:
        output = typed_output(req, None, COMPARISON_SCHEMA)
        from atlas_runtime.loop_compaction_study import read_artifact
        from atlas_runtime.quant_attribution import group_compare

        r = group_compare(
            req["protocol"],
            read_artifact(req["arm_report"]),
            read_artifact(req["reference_report"]),
            req["group"],
        )
        forwards = 0
    else:
        raise ValueError("unknown quant attribution action")
    if "output_contract" not in req:
        output["schema"] = r["schema"]
    output["value"] = r
    return [
        {
            "done": {
                "output": output,
                "device": worker.device,
                "n_forward": forwards,
                "n_rows": r["resources"]["windows"],
                "n_errors": 0,
                "n_skipped": 0,
            }
        }
    ]
