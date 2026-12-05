"""Materialize a researcher's ONNX graph as a model usable by a subsequent Agent step."""

operation_description = "把研究者的 ONNX 图落地成后续步骤可用的模型：按需把中间张量加成图输出并写出 onnx 文件。"
operation_when_not = "definition 与 source 只能给一个，且环境要装 onnx 与 protobuf；请求的中间张量没有声明或推断出的类型就报错；落地路径默认写在 ATLAS_WORK 的 constructed 目录下。"

operation_effect = "write"
operation_goals = [
   "把研究者的 ONNX 图落地成后续 Agent 可用的模型", "ONNX 模型物化", "materialize a researcher ONNX graph into a usable model",
   "write an ONNX model for a later agent step", "ONNX 图落地为模型"]
operation_port_gap = "Provide exactly one ModelProto definition or source graph. The result names the newly written model path."


def op_onnx_model(worker, req):
    from atlas_runtime.specimens.onnx_model import materialize
    result = materialize(req)
    return [{"done":dict(output={"schema":"application/json", "value":result}, device="cpu", n_forward=0)}]
