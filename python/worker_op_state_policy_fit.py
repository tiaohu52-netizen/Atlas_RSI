"""Fit and independently challenge a controller from measured pre-target states and physical interventions."""
from atlas_runtime.state_study_contracts import POLICY_FIT, RESPONSE_BANK
from worker_contracts import typed_output

operation_description = "从已测的前置状态与物理响应曲线里学出剂量与撤回规则，再在另一批文档上独立挑战候选规则树。"
operation_when_not = "拟合库与挑战库必须文档互不重叠、且测到的特征与幅度一致，对不上直接报错；挑战文档数、折数、树深度、最小行数都有合法区间，越界直接报错；它只产出规则与挑战结果，不改权重也不跑前向。"

operation_effect = "pure"
operation_ports = {"inputs": {"fit": {"schema": RESPONSE_BANK, "required": True},
                             "selection": {"schema": RESPONSE_BANK, "required": True}}, "output": POLICY_FIT}
operation_goals = [
   "从已测目标前状态与物理干预拟合并独立挑战控制器", "状态策略拟合", "fit and independently challenge a controller from measured states",
   "state policy fit with cross validation folds", "状态策略拟合与挑战"]
operation_request = {"output_contract": POLICY_FIT}
operation_required = ["se_multiple", "folds", "challenge_documents", "seed", "depths", "families", "objectives",
                      "minimum_rows", "minimum_documents", "anchor_states", "per_family", "recursion", "shortlist"]
def op_state_policy_fit(worker,req):
    from atlas_runtime.state_policy_fit import learn
    value=learn(req)
    return [{"done":{"output":typed_output(req,value,POLICY_FIT),"n_forward":0,"device":"cpu"}}]
