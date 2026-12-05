"""Learn and challenge prefix-local parameter policies on paired document traces without loading a model."""
from worker_contracts import typed_output
from worker_op_prefix_effects import EFFECTS_SCHEMA
from worker_protocol import schema_id

SELECTION_SCHEMA = schema_id("prefix_selection")
operation_description = "不装载模型，从已测的前缀效应里归纳因果前缀谓词，并在留出的挑战文档上逐条检验这些规则彼此的分歧。"
operation_when_not = "调用方必须给配对的前缀效应（effects）：拟合与选择文档重叠、pattern/clause/筛查预算非正、挑战文档数超出拟合文档数时它直接报错；它只归纳并挑战规则，不改权重也不产出前向读数，改写权重用 param_edit 或 weight_study。"

operation_effect = "pure"
operation_ports = {
    "inputs": {"effects": {"schema": EFFECTS_SCHEMA, "required": True}},
    "output": SELECTION_SCHEMA,
}
operation_goals = [
   "在配对文档轨迹上学习并挑战前缀局部参数策略", "前缀策略选择", "learn and challenge prefix local parameter policies",
   "prefix policy selection from measured prefix effects", "前缀局部参数策略"]
operation_request = {"output_contract": SELECTION_SCHEMA}
operation_required = [
    "challenge_documents", "split_seed", "pattern_tokens", "max_clauses", "minimum_documents",
    "atoms_per_family", "se_multiple", "folds", "intersections", "shortlist", "recursion",
]


def op_prefix_selection(worker,req):
    from atlas_runtime.prefix_selection import learn
    output = typed_output(req, None, SELECTION_SCHEMA)
    output["value"] = learn(req)
    return [{"done":dict(output=output,device="cpu",n_forward=0)}]
