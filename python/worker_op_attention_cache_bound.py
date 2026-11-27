"""Local attention envelopes from inline tensors or a named safetensors capture."""

from atlas_runtime.attention_cache_study import BOUND_SCHEMA
from atlas_runtime.attention_observation_contract import ATTENTION_OBSERVATION_SCHEMA


operation_effect = "read"
operation_required = ["attention"]
operation_ports = {"inputs": {"attention": {"schema": ATTENTION_OBSERVATION_SCHEMA, "required": True}}, "output": BOUND_SCHEMA}
operation_request = {"output_contract": BOUND_SCHEMA}
operation_subject = "/subject"

_TENSORS = ("query", "key", "value", "decoded_key", "decoded_value", "mask", "bias", "key_ranges")


def op_attention_cache_bound(worker, req):
    if "attention" in req:
        from atlas_runtime.attention_cache_study import study

        if set(req).intersection((*_TENSORS, "safetensors", "tensor_names", "scale", "layouts", "kv_head_map", "head_axis", "observe")):
            raise ValueError("the measured event supplies Q/K/V, scale, support and heads together")
        if req.get("output_contract", BOUND_SCHEMA) != BOUND_SCHEMA:
            raise ValueError(f"measured attention bounds provide {BOUND_SCHEMA}")
        options = {field: req[field] for field in ("condition", "comparison", "key_block", "return_contexts") if field in req}
        result = study(req["attention"], **options)
        rows = sum(len(event.get("result", {}).get("rows", ())) for event in result["events"])
        return [{"done": {"output": {"schema": BOUND_SCHEMA, "value": result}, "n_forward": 0, "n_rows": rows, "device": "cpu"}}]

    if "output_contract" in req:
        raise ValueError("a typed attention bound requires the measured attention event collection")
    from atlas_runtime.attention_cache_bound import attention_cache_bound

    fields = {k: req[k] for k in _TENSORS if k in req}
    if "safetensors" in req:
        from safetensors import safe_open
        with safe_open(req["safetensors"], framework="pt", device="cpu") as file:
            mapping = req.get("tensor_names", {name: name for name in _TENSORS if name in file.keys()})
            if set(mapping) - set(_TENSORS) or set(fields) & set(mapping):
                raise ValueError("tensor fields must have distinct, recognized input sources")
            fields.update({k: file.get_tensor(v) for k, v in mapping.items()})
    missing = {"query", "key", "value"} - fields.keys()
    if missing:
        raise ValueError(f"missing attention tensors: {sorted(missing)}")
    options = {k: req[k] for k in ("scale", "layouts", "kv_head_map", "head_axis", "key_block",
                                    "observe", "return_contexts", "condition") if k in req}
    paired = any(f"decoded_{role}" in fields for role in ("key", "value"))
    if not paired:
        if req.get("observe") is not False:
            options.setdefault("condition", {})
        options.update(observe=False, return_contexts=False)
    result = attention_cache_bound(**fields, **options)
    kind = "caller_tensor_pair" if paired else "no_decoded_cache"
    if not paired and "condition" not in options:
        kind = "legacy_identity_reference_bound"
    result["comparison"] = {"kind": kind, "provided_roles": [role for role in ("key", "value") if f"decoded_{role}" in fields]}
    return [{"done": {"output": {"schema":"application/json", "value":result},
                      "n_forward":0, "n_rows":len(result["rows"]), "device":"cpu"}}]
