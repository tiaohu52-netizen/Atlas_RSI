"""Test fixed response rules by document and material, retaining matched timing controls."""
from atlas_runtime.state_study_contracts import FEATURE_CALIBRATION, MATERIAL_AUDIT, POLICY_FIT, PRIOR_FIT, RESPONSE_BANK
from worker_contracts import typed_output

operation_description = "在同一模型、同一材料内检验固定响应规则的状态进入、剂量与撤回决策，并保留配对的时序对照。"
operation_when_not = "冻结模型、改写与面板摘要必须与响应库里记录的一致，feature_map 也必须属于同一个目标干预且执行口径相同，对不上直接报错；每篇文档只能归一个材料，重复或漏归都报错；它只复用已测响应，不跑模型也不重新量响应。"

operation_effect = "pure"
operation_ports = {"inputs": {"bank": {"schema": RESPONSE_BANK, "required": True},
                             "policy": {"schema": POLICY_FIT, "required": True},
                             "feature_map": {"schema": FEATURE_CALIBRATION, "required": False},
                             "sequential": {"schema": PRIOR_FIT, "required": False}}, "output": MATERIAL_AUDIT}
operation_goals = [
   "按文档与材料检验固定响应规则并保留配对时序对照", "材料状态审计", "test fixed response rules by document and material",
   "state material audit with matched timing controls", "按材料的响应规则审计"]
operation_request = {"output_contract": MATERIAL_AUDIT}
operation_required = ["parent_sha256", "edit_sha256", "panel_sha256", "materials", "material_weights", "bootstrap"]


def op_state_material_audit(worker,req):
    from atlas_runtime.state_material_audit import evaluate
    result=evaluate(req)
    return [{"done":{"output":typed_output(req,result,MATERIAL_AUDIT),"n_forward":0,"device":"cpu"}}]
