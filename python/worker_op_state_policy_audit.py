"""Evaluate one frozen parent-state controller on a measured target-model bank."""
from atlas_runtime.state_study_contracts import POLICY_AUDIT, POLICY_FIT, RESPONSE_BANK
from worker_contracts import typed_output

operation_description = "在已测的目标模型响应库上评估一个冻结的父状态控制器，给出逐文档漂移、bootstrap 区间以及与固定幅度基线的对照。"
operation_when_not = "响应库的干预幅度必须与冻结控制器声明的幅度一致，不一致直接报错；它只回放已测响应、不跑模型，先拟合控制器用 state_policy_fit，在线执行用 state_policy_execute。"

operation_effect = "pure"
operation_ports = {"inputs": {"bank": {"schema": RESPONSE_BANK, "required": True},
                             "policy": {"schema": POLICY_FIT, "required": True}}, "output": POLICY_AUDIT}
operation_goals = [
   "在已测目标模型响应库上评估冻结的父状态控制器", "状态策略审计", "evaluate one frozen controller on a measured response bank",
   "state policy audit with bootstrap uncertainty", "父状态控制器的审计"]
operation_request = {"output_contract": POLICY_AUDIT}
operation_required = ["bootstrap"]
def op_state_policy_audit(worker,req):
    from atlas_runtime.state_policy_evaluation import audit
    result=audit(req)
    return [{"done":{"output":typed_output(req,result,POLICY_AUDIT),"n_forward":0,"device":"cpu"}}]
