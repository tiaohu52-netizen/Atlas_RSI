"""Measure a declared loop optimization on an actual resident model."""

operation_description = "在真实常驻模型上测量声明的循环优化（加速、路由等价、宽度细化等 action），某些 action 会另写检查点。"
operation_when_not = "action 决定测什么、要不要落检查点，有些 action 需要先有导出的交接件或已审计的检查点才能继续；它不产出通用的加速结论。"

operation_port_gap = "The action selects different study inputs and may write a checkpoint."
operation_required = ["action", "study", "protocol"]
operation_goals = [
   "在真实常驻模型上测量声明的循环优化", "循环加速与路由等价性效率", "measure a declared loop optimization on a resident model",
   "loop efficiency speedup with router equivalence checks", "循环优化效率与路由等价"]


def op_loop_efficiency(worker, req, emit_observation=None):
    from atlas_runtime.loop_efficiency import run

    def progress(i, info):
        timing = req["action"] in ("routing_kernel", "channel_speed")
        value = info.get("measured", i)
        unit = "pair" if timing else "source_unit" if "measured" in info else "trial"
        emit_observation(
            {
                "observe": {
                    "node": "loop_efficiency." + req["action"],
                    "status": "ok",
                    "value": value,
                    "unit": unit,
                    "sample_count": info.get("source_units", value),
                    "meta": info,
                }
            }
        )

    r = run(worker, req, progress if emit_observation else None)
    return [
        {
            "done": {
                "output": {"schema": r["schema"], "value": r},
                **({"device": worker.known_device} if worker.known_device is not None else {}),
                "n_forward": r["resources"]["decoder_forwards"],
                "n_rows": r["resources"]["windows"],
                "n_errors": 0,
                "n_skipped": 0,
            }
        }
    ]
