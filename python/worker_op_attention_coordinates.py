"""Study exact bilinear forms or intervene on linked attention parameters and their KV coordinates."""

operation_effect = "read"
operation_port_gap = "Exact forms, finite value certificates and checkpoint measurements return different reports."


def op_attention_coordinates(worker, req):
    if sum(key in req for key in ("forms", "values", "model")) != 1:
        raise ValueError("use separate calls for exact rational forms and measured checkpoint tensors")
    if "forms" in req:
        from atlas_runtime.attention_coordinate_algebra import classify
        value = classify(req)
    elif "values" in req:
        from atlas_runtime.attention_identifiability import certificate
        value = certificate(req["keys"], req["values"], req.get("base_two_queries", ()))
    else:
        if "query_witness" in req:
            from atlas_runtime.attention_query_witness import measure as study
        elif "value_observation" in req:
            from atlas_runtime.attention_identifiability import measure as study
        else:
            from atlas_runtime.attention_coordinates import study
        from atlas_runtime.parameter_edit import ParameterEditRestoreError
        if getattr(worker, "_live_generation", None) is not None:
            raise ValueError("a separate resident model transaction is required for coordinate trials")
        spec = req["model"]
        loaded = worker.load(spec)
        try:
            value = study(loaded, req, worker.device)
        except ParameterEditRestoreError:
            worker.unload(spec)
            raise
    return [{"done": dict(output={"schema": "application/json", "value": value}, device=worker.device,
                          n_forward=value.get("forwards", 0))}]

