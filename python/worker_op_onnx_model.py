"""Materialize a researcher's ONNX graph as a model usable by a subsequent Agent step."""

operation_effect = "write"
operation_port_gap = "Provide exactly one ModelProto definition or source graph. The result names the newly written model path."


def op_onnx_model(worker, req):
    from atlas_runtime.specimens.onnx_model import materialize
    result = materialize(req)
    return [{"done":dict(output={"schema":"application/json", "value":result}, device="cpu", n_forward=0)}]
