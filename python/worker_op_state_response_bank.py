"""Measure parent internal states and physical action responses for complete documents."""
from atlas_runtime.state_study_contracts import RESPONSE_BANK
from worker_contracts import typed_output

operation_description = "测量整篇文档的前缀父状态与各幅度下的物理动作响应，写成一个带坐标与回执的响应库。"
operation_when_not = "幅度集合必须互异且含 0 与 1，控制前缀至少 3 个 token，注册文档的摘要与库路径都要核对，对不上直接报错；有活跃常驻生成会话时先关掉；它只测响应，不拟合控制器也不在线决策。"

operation_effect = "write"
operation_ports = {"output": RESPONSE_BANK}
operation_goals = [
   "测量整篇文档的父状态内部状态与物理动作响应", "状态响应库", "measure parent states and physical action responses per document",
   "build a typed response bank of states and responses", "状态与动作响应库"]
operation_request = {"output_contract": RESPONSE_BANK}
operation_required = ["model", "edit", "documents", "bank_path", "amplitudes", "sequence_block", "vocab_block",
                      "tile_elements", "fingerprint_chunk_bytes", "control_sequences", "control_max_abs_nll_error"]


def op_state_response_bank(worker,req):
    from atlas_runtime.state_response_bank import measure
    from atlas_runtime.parameter_edit import ParameterEditRestoreError
    typed_output(req,None,RESPONSE_BANK)
    if getattr(worker,"_live_generation",None) is not None:raise ValueError("use the resident generation boundary")
    spec=req["model"];before=dict(worker.load_counts)
    loaded=worker.load(spec)
    try:result=measure(loaded,req,worker.device)
    except ParameterEditRestoreError:
        worker.unload(spec)
        raise
    ledger=result["resources"]
    ledger["load_counts"]={k:v-before[k] for k,v in worker.load_counts.items()}
    if "output_contract" in req:
        result["schema"]=RESPONSE_BANK
    return [{"done":dict(output=typed_output(req,result,RESPONSE_BANK),device=worker.device,
                         n_forward=sum(ledger[k] for k in ("backbone_forwards","native_control_forwards","discovery_forwards")))}]
