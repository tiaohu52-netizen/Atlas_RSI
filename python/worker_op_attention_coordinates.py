"""Study exact bilinear forms or intervene on linked attention parameters and their KV coordinates."""

operation_description = "判定注意力算子的精确双线性形式，或在驻留模型上实测注意力参数与 KV 坐标。"
operation_when_not = "forms / values / model 三条路必须分开调用，一次只能给一条；实测那条还需要没有驻留生成会话的独立事务。"

operation_effect = "read"
operation_goals = [
   "判定精确双线性形式或测量注意力参数坐标", "注意力坐标的有限值证书", "classify exact attention bilinear forms",
   "finite value certificate for attention coordinates", "注意力坐标与双线性形式"]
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
    if "forwards" in value:
        n_forward = value["forwards"]
    elif "model" in req:
        # 实测路必须自报 forward 次数；缺了就是缺测，不是 0 次
        raise ValueError("the measured path must report the decoder forwards it performed")
    else:
        # 精确形式 / 有限值证书：这条符号路结构上不执行模型 forward
        n_forward = 0
    return [{"done": dict(output={"schema": "application/json", "value": value}, device=worker.device,
                          n_forward=n_forward)}]

