"""Compare frozen, paired interventions on held-out document panels without loading a model."""
from atlas_runtime.transfer_study_contracts import EVALUATION
from worker_contracts import typed_output

operation_description = "不装载模型，对留出的文档面板做配对比较：每格是候选臂减同文档同组别的物理父损失，按组权重汇总并给 bootstrap 区间。"
operation_when_not = "主面板之间不得重叠文档、每组至少两篇文档，组权重必须归一且非负，抽样次数与区间水平都要合法，否则直接报错；它只算已冻结臂之间的统计，不装模型也不产生新读数。"

operation_effect = "pure"
operation_ports = {"output": EVALUATION}
operation_goals = [
   "不装载模型地比较留出面板上的冻结配对干预", "迁移评估", "compare frozen paired interventions on held out panels",
   "transfer evaluation with group weights and draws", "留出面板干预评估"]
operation_request = {"output_contract": EVALUATION}
operation_required = ["arms", "primary", "group_weights", "draws", "seed", "level"]


def op_transfer_evaluation(worker, req):
    from atlas_runtime.transfer_evaluation import evaluate
    result = evaluate(req["arms"], req["primary"], group_weights=req["group_weights"], draws=req["draws"],
                      seed=req["seed"], level=req["level"], reference_arm=req.get("reference_arm"))
    return [{"done":{"output":typed_output(req,result,EVALUATION),"n_forward":0,"device":"cpu"}}]
