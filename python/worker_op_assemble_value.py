"""Fill declared JSON locations with projections of independent, typed step results."""
from copy import deepcopy
from worker_op_compute_sequence import _get,_parts,_index

operation_effect="pure"
operation_required=["schema","template","fields"]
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
