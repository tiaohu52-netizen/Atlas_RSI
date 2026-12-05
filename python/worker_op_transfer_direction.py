"""Find and measure candidate counterfactuals in one physical model using frozen upstream results."""
from atlas_runtime.transfer_study_contracts import DIRECTION, FIT_READINGS
from worker_contracts import typed_output

operation_description = "在同一物理模型里，用冻结的上游读数找出候选反事实方向并逐一测量它们的成败。"
operation_when_not = "求解要求独占模型工作区，有活跃常驻生成会话直接报错，冻结读数与物理父模型必须对得上；它只解方向，对照消融用 transfer_ablation、留出评估用 transfer_evaluation。"

operation_effect = "read"
operation_ports = {"inputs": {"fit_readings": {"schema": FIT_READINGS, "required": True}}, "output": DIRECTION}
operation_goals = [
   "用冻结的上游结果在同一物理模型里找并测候选反事实方向", "迁移方向求解", "find and measure candidate counterfactual directions",
   "solve a transfer direction on one physical model", "候选反事实迁移方向"]
operation_request = {"output_contract": DIRECTION}
operation_required = ["model", "domains", "fingerprint_chunk_bytes", "fit", "handoff", "legacy", "microbatch", "selection",
                      "tile_elements", "recursion", "scales", "shortlist", "solver_iterations"]


def op_transfer_direction(worker,req):
    from atlas_runtime.transfer_directions import solve
    from atlas_runtime.parameter_edit import ParameterEditRestoreError
    typed_output(req,None,DIRECTION)
    if getattr(worker,"_live_generation",None) is not None:
        raise ValueError("finish the active token session before a standalone transfer study")
    spec=req["model"]
    loaded=worker.load(spec)
    try:
        value=solve(loaded,req,worker.device)
    except ParameterEditRestoreError:
        worker.unload(spec)
        raise
    return [{"done":dict(output=typed_output(req,value,DIRECTION),device=worker.device,
                         n_forward=value["forward_calls"])}]
