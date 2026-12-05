"""Choose a document-reset evidence prior solely on development responses; verify on separate documents."""
from atlas_runtime.state_study_contracts import POLICY_FIT, PRIOR_FIT, RESPONSE_BANK, bank_reference
from worker_contracts import typed_output

operation_description = "只在开发响应上挑一个文档重置的证据先验，再在另一批独立文档上验证它，并给出选先验的口径与读出规则。"
operation_when_not = "开发库与选择库不能有重叠文档，候选先验不能为空，否则直接报错；策略包里的 selected 必须等于策略本身的摘要，对不上直接报错；它只回放已测响应、不跑模型，序贯执行用 state_policy_execute。"

operation_effect = "pure"
operation_ports = {"inputs": {"fit": {"schema": RESPONSE_BANK, "required": True},
                             "selection": {"schema": RESPONSE_BANK, "required": True},
                             "policy": {"schema": POLICY_FIT, "required": True}}, "output": PRIOR_FIT}
operation_goals = [
   "只在开发响应上选文档重置先验并在独立文档上验证", "状态先验拟合", "choose a document reset prior on development responses only",
   "state prior fit verified on separate documents", "文档重置证据先验"]
operation_request = {"output_contract": PRIOR_FIT}
operation_required = ["priors", "se_multiple"]


def op_state_prior_fit(worker,req):
    import math
    import numpy as np
    from atlas_runtime.state_policy_evaluation import read_bank
    from atlas_runtime.state_policy_sequential import replay
    fit_ref=bank_reference(req["fit"]);selection_ref=bank_reference(req["selection"])
    fit=read_bank(fit_ref);sel=read_bank(selection_ref)
    if set(fit.ids)&set(sel.ids):raise ValueError("overlapping development and selection")
    if not req["priors"]:raise ValueError("supply candidate prior probabilities")
    if req.get("output_contract") == PRIOR_FIT:
        from atlas_runtime.cooperative_lineage import digest

        if req["policy"]["selected"] != digest(req["policy"]["policy"]):
            raise ValueError("the controller differs from its selected digest")
    def measure(bank, prior):
        r=replay(bank,req["policy"],dict(prior=prior)); v=bank.per_doc(r["physical_delta"])
        se=float(v.std(ddof=1)/math.sqrt(len(v)))
        return dict(mean=float(v.mean()),se=se,upper=float(v.mean()+req["se_multiple"]*se),
                    doses={str(a):int(np.count_nonzero(r["doses"]==a)) for a in bank.alphas},counts=r["counts"])
    trials=[dict(prior=p,fit=measure(fit,p)) for p in req["priors"]]
    chosen=min(trials,key=lambda t:t["fit"]["upper"])["prior"]
    out=dict(prior=chosen,experts=["parent","reduced","state"],reduced_rule="largest measured amplitude at or below half the source state dose",
             selection=measure(sel,chosen),fit_trials=trials,state_policy_digest=req["policy"]["selected"],
             fit_bank_sha256=fit_ref["sha256"],selection_bank_sha256=selection_ref["sha256"],
             readout="choose nearest expert physical dose to posterior mean, tie toward zero; Bayes log probability update after each observed outcome",
             reset="new document")
    if req.get("output_contract") == PRIOR_FIT:
        out.update(fit_documents=sorted(fit.ids),selection_documents=sorted(sel.ids))
    return [{"done":{"output":typed_output(req,out,PRIOR_FIT),"n_forward":0,"device":"cpu"}}]
