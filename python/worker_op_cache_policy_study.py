"""Run a cache precision study against the decoder loaded by the ordinary model adapter."""

from atlas_runtime.cache_policy_assessment import CACHE_POLICY_MEASUREMENTS_SCHEMA
from worker_contracts import typed_output

operation_ports = {"inputs": {"sample_report": {"schema": CACHE_POLICY_MEASUREMENTS_SCHEMA, "required": False}},
                   "output": CACHE_POLICY_MEASUREMENTS_SCHEMA}
operation_request = {"output_contract": CACHE_POLICY_MEASUREMENTS_SCHEMA}
operation_required = ["model", "study", "panel"]
operation_effect = "read"


def op_cache_policy_study(worker, req):
    from atlas_runtime.cache_policy_study import run

    output = typed_output(req, None, CACHE_POLICY_MEASUREMENTS_SCHEMA)
    spec = req["model"]
    was_resident = spec in worker.resident()
    loaded = worker.load(spec)
    try:
        result = run(loaded.model, req)
    finally:
        if not was_resident:
            worker.unload(spec)
    output["value"] = result
    return [{"done": dict(output=output, device=worker.device, n_forward=result["forwards"])}]
