"""Group-128 int8 probe on a resident loop model."""

from atlas_runtime.contract.generated import schema_id

operation_description = "已发布 group-128 int8 探针请求的兼容入口：在常驻 BF16 程序上按声明分组改写权重，与未改动的父模型在同一批冻结 token 上比外部参考 NLL 与完整 logits。"
operation_when_not = "它与 weight_quant_probe 走同一个探针实现，group-128 只是请求约定：分组宽度实际由协议里的声明给出，声明与 format 不一致直接报错；它不出时延结论，写 sidecar checkpoint 用 quant_export。"

operation_effect = "read"
operation_ports = {"output": schema_id("weight_quant_probe")}
operation_goals = [
   "在常驻循环模型上做 group-128 int8 探针", "128 分组整数量化探针", "run a group 128 int8 probe on a resident loop model",
   "weight quantization probe with group 128", "group-128 int8 探针"]
operation_required = ["study", "protocol"]


def op_quant_g128(worker, req, emit_observation=None):
    import sys

    from atlas_runtime.loop_reference import read_external_rows
    from atlas_runtime.quant_g128_probe import study

    def progress(i, info):
        emit_observation(
            {
                "observe": {
                    "node": "weight_quant_probe." + str(info.get("group", "reference")),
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
    r = study(worker, raw, cases, protocol, progress if emit_observation else None)
    return [
        {
            "done": {
                "output": {"schema": r["schema"], "value": r},
                "device": worker.device,
                "n_forward": r["resources"]["decoder_forwards"],
                "n_rows": r["resources"]["windows"],
                "n_errors": 0,
                "n_skipped": 0,
            }
        }
    ]
