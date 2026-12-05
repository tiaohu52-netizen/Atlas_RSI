"""Run a reference measurement, paired comparison, or recursive edit on a resident weight-bearing model."""

operation_description = "在常驻带权模型上按调用方给的研究方案跑参考损失、配对位移或递归改写，跑完核对权重摘要没被偷偷改掉。"
operation_when_not = "只有 recursive_edit 能提交被测改写，别的方案要提交直接报错；objective.kind=token_nll 在这里不接，那要用因果研究面；声明的物理父模型对不上就报错；有活跃常驻生成会话时先关掉。"

operation_effect = "mutate"
operation_required = ["model", "study"]
operation_goals = [
   "在常驻带权模型上做参考测量、配对比较与递归改写", "权重研究", "run reference measurement and recursive weight edits",
   "weight study with paired shifts and recursive edits", "权重参考测量与递归编辑"]
operation_port_gap = "Reference loss, paired shifts and recursive edits return different reports. Recursive edits may commit stored weights."


def op_weight_study(worker, req, emit_observation=None):
    from atlas_runtime.parameter_edit import ParameterEditRestoreError
    from atlas_runtime.weight_study import run

    if getattr(worker, "_live_generation", None) is not None:
        raise ValueError("use the generation session's own research action at its current boundary")
    spec = req["model"]
    was_resident = spec in worker.resident()
    loaded = worker.load(spec)

    def publish(row):
        emit_observation({"observe": dict(node="weight_study." + row["event"], status="ok", meta=row)})

    try:
        result = run(loaded, req["study"], worker.device, publish if emit_observation else None)
    except BaseException as exc:
        if not was_resident or isinstance(exc, ParameterEditRestoreError):
            worker.unload(spec)
        raise
    return [{"done": dict(output={"schema": "application/json", "value": result},
                          device=worker.device, n_forward=result["root_forward_calls"])}]
