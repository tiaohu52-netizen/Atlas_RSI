"""Evaluate recursive output-level interventions and freeze one direction on independent selection documents."""
from atlas_runtime.transfer_study_contracts import CALIBRATION, CALIBRATION_FIT
from worker_contracts import typed_output

operation_description = "在物理模型上递归检验候选的输出分布修正，并在独立的留出文档上冻住一条方向。"
operation_when_not = "读数必须来自 fit_readings 且与同一物理父模型绑定，递归、尺度与短名单预算都是必填，对不上直接报错；它只做校准这一段，梯度读数先跑 transfer_calibration_fit，方向求解用 transfer_direction。"

operation_effect = "read"
operation_ports = {"inputs": {"fit_readings": {"schema": CALIBRATION_FIT, "required": True}}, "output": CALIBRATION}
operation_goals = [
   "评估递归输出级干预并在独立选择文档上冻结一条方向", "迁移校准", "evaluate recursive output interventions and freeze one direction",
   "transfer calibration on independent selection documents", "递归输出干预校准"]
operation_request = {"output_contract": CALIBRATION}
operation_required = ["model", "fit", "selection", "fingerprint_chunk_bytes", "folds", "microbatch", "se_multiple",
                      "tile_elements", "probe_docs", "probe_seed", "recursion", "scales", "shortlist"]


def op_transfer_calibration(worker,req):
    from atlas_runtime.parameter_edit import ParameterEditRestoreError
    from atlas_runtime.transfer_calibration import solve
    typed_output(req,None,CALIBRATION)
    if getattr(worker,"_live_generation",None) is not None:raise ValueError("use a standalone model workspace")
    try:
        result=solve(worker.load(req["model"]),req,worker.device)
    except ParameterEditRestoreError:
        worker.unload(req["model"]);raise
    return [{"done":dict(output=typed_output(req,result,CALIBRATION),device=worker.device,n_forward=result["forward_calls"])}]
