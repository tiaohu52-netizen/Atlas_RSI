"""Per-group quantization attribution arms and their comparisons."""

from atlas_runtime.quant_attribution_contract import ARM_SCHEMA, COMPARISON_SCHEMA

from worker_contracts import typed_output


ARM_ACTION = "quant_attribution_arm"
COMPARE_ACTION = "quant_attribution_compare"

operation_required = ["action", "protocol"]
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
