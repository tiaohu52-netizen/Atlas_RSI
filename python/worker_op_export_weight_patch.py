"""Publish a new local HF checkpoint from the exact acknowledged resident patch."""

from atlas_runtime.contract.generated import schema_id

operation_description = "把已确认的驻留权重补丁发布成一个新的本地 HF checkpoint。"
operation_when_not = "它只接受已确认的补丁，来源与目标路径必须给全；回执在 done.checkpoint 里，没有独立的类型化输出。"

operation_effect = "write"
operation_ports = {
    "inputs": {"patch": {"schema": schema_id("cooperative_patch"), "required": True}},
}
operation_goals = [
   "把已确认的驻留权重补丁发布成新的本地 HF checkpoint", "导出权重补丁", "publish a new local HF checkpoint from a resident patch",
   "export an acknowledged weight patch to a checkpoint", "权重补丁 checkpoint 发布"]
operation_required = ["source", "destination", "fingerprint_chunk_bytes"]
operation_port_gap = "The export receipt is in done.checkpoint and has no standalone typed output."


def op_export_weight_patch(worker, req):
    from atlas_runtime.checkpoint_patch import export
    from atlas_runtime.cooperative_study import integer

    result = export(
        worker,
        req["source"],
        req["destination"],
        req["patch"],
        integer(req["fingerprint_chunk_bytes"], 1, "fingerprint_chunk_bytes"),
    )
    return [
        {
            "done": {
                "checkpoint": result,
                "n_rows": len(result["changed_parameters"]),
                "n_forward": 0,
                "device": worker.device,
                "n_skipped": 0,
                "n_errors": 0,
            }
        }
    ]
