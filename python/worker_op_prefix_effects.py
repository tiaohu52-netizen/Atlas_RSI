"""Read the losses of all observed next-token positions on two frozen physical weight states."""
from worker_contracts import typed_output
from worker_protocol import schema_id

EFFECTS_SCHEMA = schema_id("prefix_effects")
operation_description = "读两个冻结权重状态下所有已观测下一 token 位置的损失，给出前缀位置损失效应矩阵。"
operation_when_not = "它要临时施加并恢复物理改写，因此需要独占模型工作区（驻留会话激活时报错）；它只给位置损失，不做方向决策。"

operation_effect = "mutate"
operation_ports = {"output": EFFECTS_SCHEMA}
operation_goals = [
   "读两个冻结权重状态下所有已观测下一 token 位置的损失", "前缀效应矩阵", "read next token losses on two frozen physical weight states",
   "prefix position loss effects", "前缀位置损失效应"]
operation_request = {"output_contract": EFFECTS_SCHEMA}
operation_required = ["model", "edit", "panels", "position_block", "fingerprint_chunk_bytes", "tile_elements"]
operation_port_gap = "Measures a temporary physical edit on a standalone model and restores the original state."


def op_prefix_effects(worker,req):
    from atlas_runtime.prefix_program import dense_effects
    from atlas_runtime.parameter_edit import ParameterEditRestoreError
    output = typed_output(req, None, EFFECTS_SCHEMA)
    if getattr(worker,"_live_generation",None) is not None:raise ValueError("use a standalone model workspace")
    try:r=dense_effects(worker.load(req["model"]),req,worker.device)
    except ParameterEditRestoreError:
        worker.unload(req["model"]);raise
    output["value"] = r
    return [{"done":dict(output=output,device=worker.device,n_forward=r["forward_calls"])}]
