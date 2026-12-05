"""Compute an exact two-panel document randomization rank from previously measured cells."""

from atlas_runtime.document_shift import DOCUMENT_SHIFT_SCHEMA, document_shift
from worker_contracts import typed_output

operation_description = "用已测的格子算出两面板文档随机化秩（精确计算，只看已测部分）。"
operation_when_not = "它只吃已测好的格子，不跑模型也不补测；development、audit、prior、max_half_subsets 缺一就没有秩。"

operation_effect = "pure"
operation_required = ["development", "audit", "prior", "max_half_subsets"]
operation_ports = {"inputs": {}, "output": DOCUMENT_SHIFT_SCHEMA}
operation_goals = [
   "从已测单元算两面板文档随机化秩", "文档漂移随机化秩", "exact two panel document randomization rank",
   "document shift rank from previously measured cells", "文档随机化秩"]
operation_request = {"output_contract": DOCUMENT_SHIFT_SCHEMA}


def op_document_shift(worker, req):
    result = document_shift(req["development"], req["audit"], req["prior"], req["max_half_subsets"])
    return [{"done": {"output": typed_output(req, result, DOCUMENT_SHIFT_SCHEMA), "n_forward":0, "device":"cpu"}}]
