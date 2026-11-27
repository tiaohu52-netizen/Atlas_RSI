"""Re-evaluate recorded cache observations from an Agent step without loading the model."""

from atlas_runtime.cache_policy_assessment import (
    CACHE_POLICY_ASSESSMENT_SCHEMA, CACHE_POLICY_MEASUREMENTS_SCHEMA, reassess,
)
if __package__:
    from .worker_contracts import typed_output
else:
    from worker_contracts import typed_output

operation_ports = {"inputs": {"report": {"schema": CACHE_POLICY_MEASUREMENTS_SCHEMA, "required": True}},
                   "output": CACHE_POLICY_ASSESSMENT_SCHEMA}
operation_request = {"output_contract": CACHE_POLICY_ASSESSMENT_SCHEMA}
operation_required = ["study"]
operation_effect = "read"  # The optional panel may be a digest-bound local file.


def op_cache_policy_assessment(worker, req):
    report = reassess(req["report"], req["study"], frozen=req.get("frozen"), panel=req.get("panel"))
    return [{"done": {"output": typed_output(req, report, CACHE_POLICY_ASSESSMENT_SCHEMA),
                      "device": "cpu", "n_forward": 0}}]
