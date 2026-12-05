"""Fill declared JSON locations with projections of independent, typed step results."""
from copy import deepcopy
from worker_op_compute_sequence import _get,_parts,_index

operation_description = "把独立步骤结果的投影按 JSON 指针填进调用方声明的模板位置，产出类型化值。"
operation_when_not = "它是纯组装、不跑模型：没有现成的独立结果可投影时不要用；目标位置重叠、指向已有非空值或与声明的 schema 冲突都会报错。"

operation_effect="pure"
operation_required=["schema","template","fields"]
operation_goals = [
   "把独立步骤结果的投影填进声明的 JSON 位置", "按模板组装类型化结果值", "assemble a typed value from step result projections",
   "fill declared JSON template locations from independent step outputs", "模板位置组装"]
operation_port_gap="The caller declares the output schema and dynamically names the inputs bound to template locations."


def op_assemble_value(worker,req):
    result=deepcopy(req["template"])
    schema=req["schema"]
    if not isinstance(schema,str) or not schema:
        raise ValueError("supply the assembled type")
    filled=set()
    for destination,ref in req["fields"].items():
        path=tuple(_parts(destination))
        if not path or path in filled or path==("schema",):
            raise ValueError("bind a distinct payload field")
        if any(path[:len(p)]==p or p[:len(path)]==path for p in filled):
            raise ValueError("overlapping assembly destinations")
        filled.add(path)
        parent=_get(result,path[:-1])
        if isinstance(parent,list):
            leaf=_index(path[-1])
            if parent[leaf] is not None:
                raise ValueError("cannot replace an existing array value")
        elif isinstance(parent,dict):
            leaf=path[-1]
            if leaf in parent and parent[leaf] is not None:
                raise ValueError("cannot replace an existing object value")
        else:
            raise ValueError("destination parent is not an object or array")
        parent[leaf]=deepcopy(_get(req[ref["input"]],_parts(ref.get("pointer",""))))
    if isinstance(result,dict) and "schema" in result and result["schema"]!=schema:
        raise ValueError("assembled value cannot contradict the declared schema")
    return [{"done":{"output":{"schema":schema,"value":result},"n_forward":0,"device":"cpu"}}]
