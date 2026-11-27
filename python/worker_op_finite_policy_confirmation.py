"""Evaluate fixed candidate policies on a declared finite sampling frame."""

from atlas_runtime.cache_policy_assessment import CACHE_POLICY_MEASUREMENTS_SCHEMA
from atlas_runtime.finite_policy_confirmation import FINITE_POLICY_CONFIRMATION_SCHEMA, confirm
from worker_contracts import typed_output

operation_ports = {"inputs": {"report": {"schema": CACHE_POLICY_MEASUREMENTS_SCHEMA, "required": True},
                              "sample_report": {"schema": CACHE_POLICY_MEASUREMENTS_SCHEMA, "required": False}},
                   "output": FINITE_POLICY_CONFIRMATION_SCHEMA}
operation_request = {"output_contract": FINITE_POLICY_CONFIRMATION_SCHEMA}
operation_required = ["study", "frozen", "panel"]
operation_effect = "read"  # Report and panel references can name digest-bound local files.


def op_finite_policy_confirmation(worker, req):
    return [{"done": dict(output=typed_output(req, confirm(req), FINITE_POLICY_CONFIRMATION_SCHEMA),
                          device="cpu", n_forward=0)}]
