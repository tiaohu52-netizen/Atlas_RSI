"""Compute an exact two-panel document randomization rank from previously measured cells."""

from atlas_runtime.document_shift import DOCUMENT_SHIFT_SCHEMA, document_shift
from worker_contracts import typed_output

operation_effect = "pure"
operation_required = ["development", "audit", "prior", "max_half_subsets"]
operation_ports = {"inputs": {}, "output": DOCUMENT_SHIFT_SCHEMA}
operation_request = {"output_contract": DOCUMENT_SHIFT_SCHEMA}


def op_document_shift(worker, req):
    result = document_shift(req["development"], req["audit"], req["prior"], req["max_half_subsets"])
    return [{"done": {"output": typed_output(req, result, DOCUMENT_SHIFT_SCHEMA), "n_forward":0, "device":"cpu"}}]
