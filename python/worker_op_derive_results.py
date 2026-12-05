"""Collect only explicitly requested destinations from a compiled derivation task."""
from atlas_runtime.derivation_program import RESULT_SCHEMA

operation_description = "从已编译的派生任务里，只挑出显式请求的目标值，按计划绑定导出。"
operation_when_not = "它不自己算派生值：请求的导出名必须与计划里的 target 一一对应，否则报错；没有编译好的计划就别用它。"

operation_effect = "pure"
operation_ports = {"inputs": {}, "output": RESULT_SCHEMA}
operation_goals = [
   "从已编译派生任务里只取显式请求的目标", "派生结果收集", "collect only the requested destinations from a compiled plan",
   "export derived values bound to the plan targets", "派生目标收集"]
operation_required = ["plan","exports"]


def op_derive_results(worker, req):
    exports=req["exports"]
    plan=req["plan"]
    if len(set(exports.values()))!=len(exports) or set(exports.values())!=set(plan["targets"]):
        raise ValueError("export names do not match the compiled target bindings")
    result={"schema":RESULT_SCHEMA,"plan":plan,"values":{name:req[field] for field,name in exports.items()}}
    return [{"done":{"output":{"schema":RESULT_SCHEMA,"value":result},"n_forward":0,"device":"cpu"}}]
