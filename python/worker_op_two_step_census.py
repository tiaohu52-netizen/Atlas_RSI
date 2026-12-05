"""Enumerate the full joint law for two successive tokens before and after a physical edit."""
from worker_contracts import typed_output
from worker_protocol import schema_id

SCHEMA = schema_id("two_step_census")
operation_description = "枚举物理改写前后两个连续 token 的完整联合律，按批算而不留整张 V×V 表，并给出逐首 token 的积分。"
operation_when_not = "必须给非空因果前缀、正的首 token 批大小和用于对照单次前向的首 token 下标，改写必须声明为该物理父模型，否则直接报错；有活跃常驻生成会话时直接报错。"

operation_effect = "write"
operation_ports = {"output": SCHEMA}
operation_goals = [
   "枚举物理改写前后两个连续 token 的完整联合律", "两步联合普查", "enumerate the two token joint law before and after an edit",
   "two step continuation census with per first token integrals", "两 token 联合律普查"]
operation_request = {"output_contract": SCHEMA}
operation_required = ["model", "prefix", "first_token_batch", "single_row_controls", "edit", "fingerprint_chunk_bytes", "tile_elements"]
operation_port_gap = "The optional integrals_path writes a separate per-first-token NPZ artifact."

def op_two_step_census(worker, req):
    from atlas_runtime.continuation_census import census
    from atlas_runtime.parameter_edit import ParameterEditRestoreError
    if getattr(worker, "_live_generation", None) is not None:
        raise ValueError("physical trials need an independent Worker")
    typed_output(req,None,SCHEMA)
    spec=req["model"]
    try:
        result=census(worker.load(spec),req,worker.device)
    except ParameterEditRestoreError:
        worker.unload(spec)
        raise
    return [{"done":{"output":typed_output(req,result,SCHEMA),
                     "n_forward":result["model_forward_calls"],"device":worker.device}}]
