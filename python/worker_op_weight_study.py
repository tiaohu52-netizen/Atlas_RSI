"""Run a reference measurement, paired comparison, or recursive edit on a resident weight-bearing model."""

operation_effect = "mutate"
operation_required = ["model", "study"]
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
