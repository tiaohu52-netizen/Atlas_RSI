"""Observe selected affine outputs under frozen interventions and declare exact linear state models."""
from atlas_runtime.linear_equivalence import AFFINE_REPRESENTATION
from worker_contracts import typed_output

operation_description = "在冻结干预下观测指定模块的仿射输出，并据此声明一条精确的线性状态模型。"
operation_when_not = "驻留生成会话开着时不要用：它需要自己的父状态事务；module、rows、weight_layout、cases、arms、initial 给不全就取不到仿射输出。"

operation_effect = "read"
operation_ports = {"output": AFFINE_REPRESENTATION}
operation_goals = [
   "在冻结干预下观测仿射输出并声明精确线性状态模型", "仿射表示与线性状态抽取", "extract affine representation under frozen interventions",
   "exact linear state model from measured affine outputs", "仿射表示与线性状态模型"]
operation_request = {"output_contract": AFFINE_REPRESENTATION}
operation_required = ["model", "module", "rows", "weight_layout", "cases", "arms", "initial", "axes", "tile_elements"]
operation_port_gap = "Writing standalone definitions via directory is available in the explicit legacy request."


def op_affine_representation(worker, req):
    from atlas_runtime.affine_observation import extract
    from atlas_runtime.parameter_edit import ParameterEditRestoreError
    typed_output(req, None, AFFINE_REPRESENTATION)
    if "output_contract" in req and "directory" in req:
        raise ValueError("use the explicit JSON request to save standalone linear definitions")
    if getattr(worker,"_live_generation",None) is not None:
        raise ValueError("use a separate worker or close the active generation session")
    spec = req["model"]
    was_resident = spec in worker.resident()
    loaded = worker.load(spec)
    try:
        value = extract(loaded,req,worker.device)
    except BaseException as exc:
        if not was_resident or isinstance(exc,ParameterEditRestoreError):
            worker.unload(spec)
        raise
    if "output_contract" in req:
        value["schema"] = AFFINE_REPRESENTATION
    return [{"done":dict(output=typed_output(req,value,AFFINE_REPRESENTATION),device=worker.device,
                         n_forward=value["forward_calls"])}]
