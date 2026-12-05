"""Construct matched-size gradient ablations on the same frozen model."""
from atlas_runtime.transfer_study_contracts import ABLATIONS, DIRECTION, FIT_READINGS
from worker_contracts import typed_output

operation_description = "在同一冻结模型上构造与被提名改写等规模的梯度消融对照：拿候选方向的位移范数当预算，造同尺寸的公共下降方向。"
operation_when_not = "梯度读数必须与冻结选择器输入的摘要一致、控制区域必须落在拟合坐标上，且被提名候选在该区域里不能是零位移，否则直接报错；它只造对照方向，不改权重也不做留出评估，评估用 transfer_evaluation。"

operation_effect = "read"
operation_ports = {"inputs": {"frozen": {"schema": DIRECTION, "required": True},
                             "fit_readings": {"schema": FIT_READINGS, "required": True}}, "output": ABLATIONS}
operation_goals = [
   "在同一冻结模型上构造等规模的梯度消融", "迁移梯度消融", "construct matched size gradient ablations on a frozen model",
   "gradient ablation controls for a transfer study", "等规模梯度消融"]
operation_request = {"output_contract": ABLATIONS}
operation_required = ["model", "fingerprint_chunk_bytes", "gradient_groups", "region", "solver_iterations", "tile_elements"]


def op_transfer_ablation(worker,req):
    from atlas_runtime.parameter_edit import ParameterEditRestoreError
    from atlas_runtime.transfer_ablation import ablate
    typed_output(req,None,ABLATIONS)
    if getattr(worker,"_live_generation",None) is not None:
        raise ValueError("finish the active token session before the gradient controls")
    spec=req["model"]
    try:
        result=ablate(worker.load(spec),req)
    except ParameterEditRestoreError:
        worker.unload(spec)
        raise
    return [{"done":dict(output=typed_output(req,result,ABLATIONS),device=worker.device,n_forward=0)}]
