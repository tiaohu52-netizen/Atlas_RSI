"""Audit physical online decisions with optional shadow probabilities of the already observed token."""
from atlas_runtime.state_study_contracts import POLICY_FIT, PRIOR_FIT, RESPONSE_BANK, SEQUENTIAL_DOSE, bank_reference
from worker_contracts import typed_output

operation_description = "在已测响应库上按文档重置的序贯证据审计物理在线决策，给出逐文档的漂移区间和已选剂量分布。"
operation_when_not = "冻结先验必须是为同一控制器冻的，审计库也不能与先验评估用过的库或文档重叠，否则直接报错；它只回放已测响应，不跑模型也不重新量响应，在线决策用 state_policy_execute。"

operation_effect = "pure"
operation_ports = {"inputs": {"bank": {"schema": RESPONSE_BANK, "required": True},
                             "policy": {"schema": POLICY_FIT, "required": True},
                             "frozen": {"schema": PRIOR_FIT, "required": True}}, "output": SEQUENTIAL_DOSE}
operation_goals = [
   "审计物理在线决策并给出已观测 token 的影子概率", "序贯剂量审计",
   "audit sequential physical online decisions with shadow probabilities",
   "sequential dose evaluation over a response bank", "序贯在线决策审计"]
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
