"""Decide equivalence for declared rational linear state models."""
from atlas_runtime.linear_equivalence import AFFINE_REPRESENTATION, LINEAR_EQUIVALENCE
from worker_contracts import typed_output

operation_description = "判定两个有理线性状态模型是否等价，给出 equivalent、different 或 undetermined 判定与可复算的见证（纯计算）。"
operation_when_not = "两侧的动作、输出或初态名字对不齐就不能比较；判定为 undetermined 说明基搜索上限到了，不等于不等价，要放宽 max_basis 或补探针；被比较的表示必须是内联的确切表示。"

operation_effect = "pure"
operation_ports = {"inputs": {"representation": {"schema": AFFINE_REPRESENTATION, "required": True}},
                   "output": LINEAR_EQUIVALENCE}
operation_goals = [
   "判定有理线性状态模型是否等价", "线性等价判定", "decide equivalence of declared rational linear state models",
   "linear equivalence verdict for a measured pair", "线性状态模型等价判定"]
operation_request = {"output_contract": LINEAR_EQUIVALENCE}
operation_required = []
operation_port_gap = "The typed recipe uses the recorded left and right pair. Explicit JSON can compare separately supplied definitions or paths."


def op_linear_equivalence(worker, req):
    from atlas_runtime.cooperative_lineage import digest
    from atlas_runtime.linear_equivalence import compare

    typed_output(req, None, LINEAR_EQUIVALENCE)
    if "representation" in req or "output_contract" in req:
        pair = req.get("representation")
        if ("left" in req or "right" in req or not isinstance(pair, dict)
                or pair.get("schema") != AFFINE_REPRESENTATION):
            raise ValueError("supply one typed affine receipt with its measured left and right pair")
        left, right = pair.get("left"), pair.get("right")
        if any(not isinstance(operand, dict) or "path" in operand for operand in (left, right)):
            raise ValueError("the measured pair must contain two inline exact representations")
    else:
        from atlas_runtime.specimens.linear_model import read_definition

        left, right = read_definition(req["left"]), read_definition(req["right"])
    study = compare(left, right, probes=req.get("probes", ()), max_basis=req.get("max_basis"))
    if "output_contract" in req:
        study.update(schema=LINEAR_EQUIVALENCE, operands_sha256={"left": digest(left), "right": digest(right)})
    return [{"done": dict(output=typed_output(req,study,LINEAR_EQUIVALENCE),device="cpu",n_forward=0)}]
