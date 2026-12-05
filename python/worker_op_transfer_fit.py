"""Measure the physical gradients and paired response of a frozen edit on development documents."""
from atlas_runtime.transfer_study_contracts import FIT_READINGS
from worker_contracts import typed_output

operation_description = "在开发文档上量出冻结改写的物理梯度与配对响应，作为后续方向求解的读数。"
operation_when_not = "它要在声明的物理父模型上做，读数归属靠指纹核对；同一 worker 上有活跃常驻生成会话直接报错；它只产读数不选方向，求方向用 transfer_direction。"

operation_effect = "read"
operation_ports = {"output": FIT_READINGS}
operation_goals = [
   "在开发文档上测冻结改写的物理梯度与配对响应", "迁移拟合读数", "measure physical gradients and paired response of a frozen edit",
   "transfer fit readings on development documents", "冻结改写梯度与响应拟合"]
operation_request = {"output_contract": FIT_READINGS}
operation_required = ["model", "fit", "legacy", "fingerprint_chunk_bytes", "max_coordinates", "microbatch", "tile_elements"]


def op_transfer_fit(worker,req):
    from atlas_runtime.transfer_fit import acquire
    from atlas_runtime.parameter_edit import ParameterEditRestoreError
    typed_output(req,None,FIT_READINGS)
    if getattr(worker,"_live_generation",None) is not None:
        raise ValueError("finish the active token session before a standalone transfer study")
    spec = req["model"]
    loaded = worker.load(spec)
    try:
        result = acquire(loaded,req,worker.device)
    except ParameterEditRestoreError:
        worker.unload(spec)
        raise
    return [{"done":dict(output=typed_output(req,result,FIT_READINGS),
                         device=worker.device,n_forward=result["forward_calls"])}]
