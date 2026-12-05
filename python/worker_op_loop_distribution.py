"""Measure full output distributions for matched one- and two-loop forward passes."""

operation_description = "测量一跳与两跳前向的完整输出分布；study 带 reference_corpus 时产出参照似然，否则是循环分布。"
operation_when_not = "它要一个 study 并在真实模型上跑成对前向，不是单点读数；结果只覆盖所声明的文档与版本，总体、新编辑与任务级结果仍属未定；输出类型随 reference_corpus 变，不能当成定值。"

operation_effect = "read"
operation_required = ["study"]
operation_goals = [
   "测量一跳与两跳前向的完整输出分布", "循环输出分布", "measure matched one loop and two loop output distributions",
   "loop distribution against reference likelihood", "一跳与两跳的输出分布"]
operation_port_gap = "Output type varies by study.reference_corpus: reference likelihood or loop distribution."


def op_loop_distribution(worker, req, emit_observation=None):
    from atlas_runtime.loop_distribution import run

    def progress(step, index, meta):
        emit_observation(
            {
                "observe": {
                    "node": "loop_distribution." + step,
                    "status": "ok",
                    "value": index,
                    "unit": "window",
                    "sample_count": index,
                    "meta": meta,
                }
            }
        )

    result = run(worker, req, progress if emit_observation else None)
    return [
        {
            "done": {
                "output": {"schema": result["schema"], "value": result},
                "device": worker.device,
                "n_rows": result["resources"]["windows"],
                "n_forward": result["resources"]["decoder_forwards"],
                "n_errors": 0,
                "n_skipped": 0,
            }
        }
    ]
