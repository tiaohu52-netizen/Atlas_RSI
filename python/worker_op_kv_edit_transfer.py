"""Replay a measured state policy through matched incremental-cache execution paths."""

operation_description = "在已测状态策略上重放增量缓存路径：method=finite_state 只认证转移表不跑模型，method=incremental 在加载的模型上跑成对缓存试验。"
operation_when_not = "incremental 臂要求独占 worker（驻留会话激活时报错）、固定父链与可逆权重日志；只想认证转移表就用 method=finite_state，它不产生任何前向。"

operation_port_gap = "finite_state certifies transition tables without model execution. incremental measures paired cache trials on a loaded model."
operation_goals = [
   "在增量缓存路径上重放已测状态策略", "有限状态转移表认证", "replay a measured state policy through incremental cache paths",
   "certify finite state cache transition tables", "缓存路径状态策略重放"]

def op_kv_edit_transfer(worker, req, emit_observation=None):
    if req.get("method")=="finite_state":
        from atlas_runtime.kv_reuse_equivalence import certify
        return [{"done": {"output": {"schema": "application/json", "value": certify(req)},
                          "n_forward": 0, "device": "cpu"}}]
    if req.get("method", "incremental")!="incremental":
        raise ValueError("unknown cache-transfer experiment")
    from atlas_runtime.kv_edit_transfer import study
    from atlas_runtime.parameter_edit import ParameterEditRestoreError
    if getattr(worker, "_live_generation", None) is not None:
        raise ValueError("use a separate worker for paired KV trials")
    def observed(document,count,targets):
        emit_observation({"observe":dict(node="kv_edit_transfer",status="ok",unit="document",value=count,
                                         meta=dict(document=document,targets=targets))})
    model = req["model"]
    try:
        result = study(worker.load(model), req, worker.device, observed if emit_observation else None)
    except ParameterEditRestoreError:
        worker.unload(model)
        raise
    forwards=sum(arm["forwards"] for row in result["documents"] for arm in row["executions"].values())
    return [{"done": {"output": {"schema": "application/json", "value": result},
                      "device": worker.device, "n_forward": forwards}}]
