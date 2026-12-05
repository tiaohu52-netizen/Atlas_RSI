"""Read actual parent states, choose each dose before the outgoing token and restore the physical parent."""
from atlas_runtime.state_study_contracts import FEATURE_CALIBRATION, POLICY_EXECUTION, POLICY_FIT
from worker_contracts import typed_output

operation_description = "在真实因果前缀上跑自适应权重控制器：每一步先读父状态、在出口 token 之前选好剂量，再恢复物理父状态。"
operation_when_not = "它要独占一个 worker：同一 worker 上有活跃常驻生成会话直接报错，参数改写恢复失败会抛 ParameterEditRestoreError 并卸载模型；它只在一个声明的模型与候选改写上逐 token 执行，离线评估用 state_policy_audit。"

operation_effect = "read"
operation_ports = {"inputs": {"policy": {"schema": POLICY_FIT, "required": True},
                             "feature_map": {"schema": FEATURE_CALIBRATION, "required": False}},
                   "output": POLICY_EXECUTION}
operation_goals = [
   "读真实父状态、在出 token 前选剂量并恢复物理父状态", "状态策略在线执行",
   "read parent states and choose each dose before the outgoing token",
   "execute a state policy online with physical restore", "逐 token 的剂量选择"]
operation_request = {"output_contract": POLICY_EXECUTION}
operation_required = ["model", "edit", "steps", "fingerprint_chunk_bytes", "tile_elements", "sequence_block", "vocab_block"]


def op_state_policy_execute(worker,req):
    from atlas_runtime.state_policy_execute import execute
    from atlas_runtime.parameter_edit import ParameterEditRestoreError
    typed_output(req,None,POLICY_EXECUTION)
    if getattr(worker,"_live_generation",None) is not None:raise ValueError("use a separate resident worker for independent prefix trials")
    spec=req["model"];loaded=worker.load(spec)
    try:r=execute(loaded,req,worker.device)
    except ParameterEditRestoreError:
        worker.unload(spec)
        raise
    done={"output":typed_output(req,r,POLICY_EXECUTION),"device":worker.device}
    if req.get("output_contract") == POLICY_EXECUTION:
        done["n_forward"]=r["native_output_forwards"]+r["sensor_backbone_forwards"]
    return [{"done":done}]
