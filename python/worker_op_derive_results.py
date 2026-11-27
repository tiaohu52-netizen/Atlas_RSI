"""Collect only explicitly requested destinations from a compiled derivation task."""
from atlas_runtime.derivation_program import RESULT_SCHEMA

operation_effect = "pure"
operation_ports = {"inputs": {}, "output": RESULT_SCHEMA}
operation_required = ["plan","exports"]


def op_derive_results(worker, req):
    exports=req["exports"]
    plan=req["plan"]
    if len(set(exports.values()))!=len(exports) or set(exports.values())!=set(plan["targets"]):
        raise ValueError("export names do not match the compiled target bindings")
    result={"schema":RESULT_SCHEMA,"plan":plan,"values":{name:req[field] for field,name in exports.items()}}
    return [{"done":{"output":{"schema":RESULT_SCHEMA,"value":result},"n_forward":0,"device":"cpu"}}]
