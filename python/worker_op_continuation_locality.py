"""Bound sequence-distribution effects from tables or independently rerun physical histories."""

operation_description = "从条件概率表或独立重跑的物理历史，给序列分布效应定上界。"
operation_when_not = "条件表与真模型只能二选一，同时给会报错；物理那条需要没有驻留生成会话的独立 worker，它给的是上界而不是等价性判定。"

operation_effect = "read"
operation_goals = [
   "从条件表或独立物理重跑界定序列分布效应", "续写局部性上界", "bound sequence distribution effects from conditional tables",
   "physical continuation locality trial bound", "序列分布效应上界"]
operation_port_gap = "Conditional tables and physical checkpoint trials return different evidence envelopes."

def op_continuation_locality(worker, req):
    if "conditionals" in req:
        if "model" in req:
            raise ValueError("select a conditional table or an actual model")
        from atlas_runtime.continuation_locality import table_bound
        result, forwards, device = table_bound(req), 0, "cpu"
    else:
        from atlas_runtime.physical_locality import measure
        from atlas_runtime.parameter_edit import ParameterEditRestoreError
        if getattr(worker, "_live_generation", None) is not None:
            raise ValueError("physical trials need an independent Worker")
        spec = req["model"]
        try:
            result = measure(worker.load(spec), req, worker.device)
        except ParameterEditRestoreError:
            worker.unload(spec)
            raise
        forwards, device = result["forward_calls"], worker.device
    return [{"done": {"output":{"schema":"application/json","value":result}, "n_forward":forwards,"device":device}}]
