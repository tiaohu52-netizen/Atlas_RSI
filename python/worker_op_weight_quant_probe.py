"""Measure declared int8 weight expressions against the resident BF16 program."""

from atlas_runtime.contract.generated import schema_id

operation_description = "把声明的 int8 权重表达式在内存里改写成对称逐输出通道量化值，与未改动的 BF16 父模型在同一批冻结 token 上比外部参考 NLL 与完整 logits，测完还原并校验权重摘要。"
operation_when_not = "只给存储前景，不给时延结论：省带宽要等真有量化 kernel 才谈得上；探针绑定到某个常驻循环程序与权重摘要，对不上直接报错；它不写 checkpoint，落盘用 quant_export。"

operation_effect = "read"
operation_ports = {"output": schema_id("weight_quant_probe")}
operation_goals = [
   "把声明的 int8 权重表达式与常驻 BF16 程序对比", "权重量化探针",
   "compare declared int8 weight expressions against a BF16 program",
   "weight quantization probe with per group reports", "int8 权重表达式探针"]
operation_required = ["study", "protocol"]


def op_weight_quant_probe(worker, req, emit_observation=None):
    from atlas_runtime.weight_quant_probe import study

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
