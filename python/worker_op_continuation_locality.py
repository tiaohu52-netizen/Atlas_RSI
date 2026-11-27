"""Bound sequence-distribution effects from tables or independently rerun physical histories."""

operation_effect = "read"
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
