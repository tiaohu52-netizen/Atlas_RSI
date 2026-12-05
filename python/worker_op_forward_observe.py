"""Observe several selections on one model forward through the ordinary Worker."""
from worker_inputs import reject_unsupported_primitives, same_execution_device

operation_description = "在一次模型前向里观测若干选择点（普通 Worker 路径）。"
operation_when_not = "驻留会话里的生成过程不要用它：那属于 live 读数。"

operation_returns = "application/json"
operation_effect = "read"
operation_required = ["model", "consumers"]
operation_ports = {"inputs": {"consumers": {"schema": "application/json", "required": True}},
                   "output": operation_returns}
operation_goals = [
   "在一次前向里观测多个选择", "前向观测投影", "observe several selections in one model forward",
   "forward observation projections through the ordinary worker", "一次前向多选择观测"]


def op_forward_observe(worker, request):
    reject_unsupported_primitives(request)
    if request.get("interventions"):
        raise ValueError("forward_observe is read-only; use capture for explicit intervention phases")
    if "forward_context" in request:
        raise ValueError("supply the complete call with args/kwargs; forward_context belongs to framed capture")
    if getattr(worker, "_live_generation", None) is not None:
        raise ValueError("use a live research action to observe an open revision")
    model = request.get("model")
    if not isinstance(model, str) or not model:
        raise ValueError("forward_observe requires a model spec")
    if "device" in request and not same_execution_device(request["device"], worker.device):
        raise ValueError("forward_observe request device differs from the worker execution device")
    from atlas_runtime.forward_observe import run_observation

    loaded = worker.load(model, request.get("adapter", ""))
    report = run_observation(loaded, request, worker.device)
    manifest, meta = loaded.manifest or {}, loaded.meta or {}
    report["model"] = {"spec": model, "adapter": meta.get("adapter") or manifest.get("adapter"),
                       "weight_hash": manifest.get("weight_hash"),
                       "synthetic": meta.get("synthetic")}
    results = report["consumers"]
    return [{"done": {"output": {"schema": operation_returns, "value": report}, "n_forward": report["model_forward_calls"],
                      "n_rows": len(results), "n_errors": sum(value["status"] != "observed" for value in results.values()),
                      "device": worker.device}}]

