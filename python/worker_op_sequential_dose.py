"""Audit physical online decisions with optional shadow probabilities of the already observed token."""
from atlas_runtime.state_study_contracts import POLICY_FIT, PRIOR_FIT, RESPONSE_BANK, SEQUENTIAL_DOSE, bank_reference
from worker_contracts import typed_output

operation_effect = "pure"
operation_ports = {"inputs": {"bank": {"schema": RESPONSE_BANK, "required": True},
                             "policy": {"schema": POLICY_FIT, "required": True},
                             "frozen": {"schema": PRIOR_FIT, "required": True}}, "output": SEQUENTIAL_DOSE}
operation_request = {"output_contract": SEQUENTIAL_DOSE}
operation_required = ["bootstrap"]


def op_sequential_dose(worker,req):
    from atlas_runtime.cooperative_lineage import digest
    from atlas_runtime.state_policy_evaluation import read_bank
    from atlas_runtime.state_policy_sequential import audit_sequential
    ref=bank_reference(req["bank"])
    bank=read_bank(ref)
    policy=req["policy"]
    frozen=req["frozen"]
    if req.get("output_contract") == SEQUENTIAL_DOSE:
        policy_digest=digest(policy.get("policy",policy))
        if frozen["state_policy_digest"] != policy_digest:
            raise ValueError("the prior was frozen for a different controller")
        earlier={frozen[key].removeprefix("sha256:") for key in ("fit_bank_sha256","selection_bank_sha256")}
        docs=set(frozen["fit_documents"])|set(frozen["selection_documents"])
        if ref["sha256"].removeprefix("sha256:") in earlier or docs.intersection(bank.ids):
            raise ValueError("the audit bank overlaps the prior evaluation")
    result=audit_sequential(bank,policy,frozen,req["bootstrap"])
    if req.get("output_contract") == SEQUENTIAL_DOSE:
        changes=result["results"]["physical_delta"]["chosen_delta_by_doc"]
        result.update(schema=SEQUENTIAL_DOSE,subject=digest([ref["sha256"],policy_digest,frozen["prior"]]),
                      document_ids=bank.ids,physical_document_deltas=[changes[name] for name in bank.ids])
    return [{"done":{"output":typed_output(req,result,SEQUENTIAL_DOSE),"n_forward":0,"device":"cpu"}}]
