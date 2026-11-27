"""Evaluate one frozen parent-state controller on a measured target-model bank."""
from atlas_runtime.state_study_contracts import POLICY_AUDIT, POLICY_FIT, RESPONSE_BANK
from worker_contracts import typed_output

operation_effect = "pure"
operation_ports = {"inputs": {"bank": {"schema": RESPONSE_BANK, "required": True},
                             "policy": {"schema": POLICY_FIT, "required": True}}, "output": POLICY_AUDIT}
operation_request = {"output_contract": POLICY_AUDIT}
operation_required = ["bootstrap"]
def op_state_policy_audit(worker,req):
    from atlas_runtime.state_policy_evaluation import audit
    result=audit(req)
    return [{"done":{"output":typed_output(req,result,POLICY_AUDIT),"n_forward":0,"device":"cpu"}}]
