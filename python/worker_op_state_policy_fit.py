"""Fit and independently challenge a controller from measured pre-target states and physical interventions."""
from atlas_runtime.state_study_contracts import POLICY_FIT, RESPONSE_BANK
from worker_contracts import typed_output

operation_effect = "pure"
operation_ports = {"inputs": {"fit": {"schema": RESPONSE_BANK, "required": True},
                             "selection": {"schema": RESPONSE_BANK, "required": True}}, "output": POLICY_FIT}
operation_request = {"output_contract": POLICY_FIT}
operation_required = ["se_multiple", "folds", "challenge_documents", "seed", "depths", "families", "objectives",
                      "minimum_rows", "minimum_documents", "anchor_states", "per_family", "recursion", "shortlist"]
def op_state_policy_fit(worker,req):
    from atlas_runtime.state_policy_fit import learn
    value=learn(req)
    return [{"done":{"output":typed_output(req,value,POLICY_FIT),"n_forward":0,"device":"cpu"}}]
