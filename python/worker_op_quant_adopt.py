"""Adopt certified int8 weight expressions on a resident loop model."""

from atlas_runtime.contract.generated import schema_id

operation_description = "在常驻循环模型上采纳已认证的 int8 权重表达式，给出质量、流量与常驻字节三方面的实测结果。"
operation_when_not = "必须给与该常驻模型一致的 study 与 protocol：权重摘要对不上直接报错，外部参考语料读不出来同样报错；它只做采纳与计量，不把 int8 权重写成 checkpoint，落盘用 quant_export。"

operation_effect = "mutate"
operation_ports = {"output": schema_id("loop_efficiency")}
operation_goals = [
   "在常驻循环模型上采纳已认证的 int8 权重表达式", "量化采纳", "adopt certified int8 weight expressions on a resident loop model",
   "int8 adoption with per group reports", "int8 权重表达式采纳"]
operation_required = ["study", "protocol"]


def op_quant_adopt(worker, req, emit_observation=None):
    from atlas_runtime.quant_adopt_study import study

    def progress(i, info):
        emit_observation(
            {
                "observe": {
                    "node": "quant_adopt." + str(info.get("group", "reference")),
                    "status": "ok",
                    "value": i,
                    "unit": "case",
                    "sample_count": info.get("source_units", i),
                    "meta": info,
                }
            }
        )

    raw, protocol = req["study"], req["protocol"]
    from atlas_runtime.loop_reference import read_external_rows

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
