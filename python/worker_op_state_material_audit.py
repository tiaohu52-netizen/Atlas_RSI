"""Test fixed response rules by document and material, retaining matched timing controls."""
from atlas_runtime.state_study_contracts import FEATURE_CALIBRATION, MATERIAL_AUDIT, POLICY_FIT, PRIOR_FIT, RESPONSE_BANK
from worker_contracts import typed_output

operation_effect = "pure"
operation_ports = {"inputs": {"bank": {"schema": RESPONSE_BANK, "required": True},
                             "policy": {"schema": POLICY_FIT, "required": True},
                             "feature_map": {"schema": FEATURE_CALIBRATION, "required": False},
                             "sequential": {"schema": PRIOR_FIT, "required": False}}, "output": MATERIAL_AUDIT}
operation_request = {"output_contract": MATERIAL_AUDIT}
operation_required = ["parent_sha256", "edit_sha256", "panel_sha256", "materials", "material_weights", "bootstrap"]


def op_state_material_audit(worker,req):
    from atlas_runtime.state_material_audit import evaluate
    result=evaluate(req)
    return [{"done":{"output":typed_output(req,result,MATERIAL_AUDIT),"n_forward":0,"device":"cpu"}}]
