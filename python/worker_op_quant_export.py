"""Write the mixed-precision checkpoint with certified int8 expressions as tensors."""

from atlas_runtime.contract.generated import schema_id

operation_description = "把已认证的 int8 权重表达式写成混合精度 checkpoint：保留全部源张量，另加一个 sidecar 存放各输出行的 int8 值与 FP32 刻度，并用声明把它绑到实现身份与采纳证据。"
operation_when_not = "必须带 action=quant_adopt 的采纳报告，且父模型、程序与分组要对得上，对不上直接报错；它只落盘 checkpoint，不测质量也不比时延，实测先跑 quant_adopt，导出后的部署验证用 quant_deploy。"

operation_effect = "write"
operation_ports = {"output": schema_id("loop_efficiency")}
operation_goals = [
   "把认证的 int8 表达式写成混合精度 checkpoint 张量", "量化导出",
   "write a mixed precision checkpoint from certified int8 expressions",
   "export certified int8 tensors as a checkpoint", "混合精度 checkpoint 导出"]
operation_required = ["study", "protocol", "adopt_report"]
operation_port_gap = "adopt_report must have action=quant_adopt plus matching parent, program and groups."


def op_quant_export(worker, req, emit_observation=None):
    from atlas_runtime.loop_compaction_study import read_artifact
    from atlas_runtime.quant_export import export

    adopt = read_artifact(req["adopt_report"])
    r = export(worker, req["study"], req["protocol"], adopt, evidence_path=req.get("adopt_report_path"))
    return [
        {
            "done": {
                "output": {"schema": r["schema"], "value": r},
                "device": worker.device,
                "n_forward": 0,
                "n_rows": r["evidence"]["manifest"]["tensors"],
                "n_errors": 0,
                "n_skipped": 0,
            }
        }
    ]
