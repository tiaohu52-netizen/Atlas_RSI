"""worker_op_ping -- ``op=ping``：探活（不碰模型，所以没有读数，也不带测量收据）。

PY-9 只约束**返回测量数据**的 op：探活不返回任何量，收据字段在这里留 None，
而不是编一个 0 假装「这次前向发生在 CPU 上、耗时 0 秒」。
"""
from __future__ import annotations

from typing import Any, Dict, List

operation_description = "探活 worker 并返回零读数；带 inventory=true 时附带已注册操作、模式索引与投影索引。"
operation_when_not = "它不碰模型也不产读数，收据字段留空而不是编 0；取模型命令清单时 worker_op_command 不可用只会报 needs_backend。"

operation_effect = "read"
operation_required = []
operation_goals = [
   "探活 worker 并返回零读数", "列出已注册操作与投影索引", "ping the worker and list registered operations",
   "worker liveness check with operation inventory", "worker 探活与操作清单"]


def op_ping(session: Any, req: Dict[str, Any] | None = None) -> List[Dict[str, Any]]:
    done = {"n_rows": 0, "n_skipped": 0, "n_errors": 0,
                      "elapsed_sec": 0.0, "peak_alloc_gib": None,
                      "device": session.known_device, "dtype": None, "seed": None,
                      "model_digest": None, "ir_digest": {}, "ir_missing": [],
                      "hits": {}, "n_forward": 0, "level": "l1"}
    if req and req.get("inventory") is True:
        from atlas_runtime.forward_projections import inventory as projection_inventory
        from worker_protocol import operation_index, mode_index, worker_ops

        done["operations"] = worker_ops()
        done["operation_index"] = operation_index(discovery=True)
        done["mode_index"] = mode_index(done["operation_index"])
        done["projection_index"] = projection_inventory()
        try:
            from worker_op_command import inventory
            done["model_commands"] = {"status": "declared", **inventory()}
        except ImportError as exc:
            done["model_commands"] = {"status": "needs_backend", "reason": str(exc)}
    return [{"done": done}]
