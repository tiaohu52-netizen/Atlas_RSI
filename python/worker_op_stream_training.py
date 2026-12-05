"""Caller-directed training measurement or update on a Worker-resident model."""
from worker_contracts import typed_output
from worker_protocol import schema_id

SCHEMA = schema_id("stream_training_step")
operation_description = "按调用方给的训练数据与参数，在常驻模型上跑一步加权 SGD 方向与可逆的候选测量，并按需提交这次更新。"
operation_when_not = "objective.kind 必须是已安装的 atlas.training_objectives 条目，缺了会回 needs_backend；提交后若执行图失效会抛 ParameterEditRestoreError；本 worker 本不驻留且这步没提交时会把模型卸掉；它只做一步训练，不负责多步编排。"

operation_effect = "mutate"
operation_ports = {"output": SCHEMA}
operation_goals = [
   "在常驻模型上按调用方指令做训练测量或更新", "流式训练步骤", "caller directed training measurement or update on a resident model",
   "stream training step with committed flag", "流式训练测量与更新"]
operation_request = {"output_contract": SCHEMA}
operation_required = ["model", "train", "parameters"]


def op_stream_training(worker, req, emit_observation=None):
    from atlas_runtime.loop_graph_profile import invalidate_writes, suspend_graph
    from atlas_runtime.stream_training import stream_request
    from atlas_runtime.parameter_edit import ParameterEditRestoreError

    typed_output(req, None, SCHEMA)
    spec = req["model"]
    was_resident = spec in worker.resident()
    loaded = worker.load(spec)

    def observe(reading):
        emit_observation({"observe": dict(node="stream_training." + reading["event"], status="ok", meta=reading)})

    try:
        with suspend_graph(loaded):
            result = stream_request(loaded.model, req, on_event=observe if emit_observation else None)
        if result["committed"]:
            try:
                invalidate_writes(getattr(loaded, "graph_execution", None), result["edits"])
            except BaseException as exc:
                raise ParameterEditRestoreError("training committed but execution graph invalidation failed") from exc
    except BaseException as exc:
        if not was_resident or isinstance(exc, ParameterEditRestoreError):
            worker.unload(spec)
        raise
    if not was_resident and not result["committed"]:
        worker.unload(spec)
    result["resident_scope"] = "current Worker process"
    return [{"done": dict(output=typed_output(req, result, SCHEMA), device=worker.device,
                          n_forward=result["resources"]["forward_calls"])}]
