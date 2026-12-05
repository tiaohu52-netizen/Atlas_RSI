"""worker_op_unload -- ``op=unload``：显式释放一条已装载模型。

调用者可以在进程内按模型身份显式释放驻留资源。
"""
from __future__ import annotations

from typing import Any, Dict, List

operation_description = "显式释放一条已装载模型，并回出它是否真的卸掉了、当前还剩哪些常驻模型与本进程 RSS。"
operation_when_not = "它只按模型身份动本 worker 进程内的常驻缓存，别的进程或其它 worker 的驻留不受影响；模型本来没驻留时回 released=False 而不是报错。"

operation_effect = "mutate"
operation_required = ["model"]
operation_goals = [
   "显式释放已装载模型并报告剩余常驻", "模型卸载", "release a loaded model from the worker cache",
   "unload a resident model and list remaining residents", "常驻模型显式释放"]
operation_port_gap = "The control receipt reports removal from the current Worker cache and the remaining residents."


#: kB → MiB 的整数换算因子（VmRSS 的单位改写，不是派生量）。
n_kb_per_mib = 1024


def _rss_mib() -> float:
    """当前进程 RSS（MiB）；读不到就是读不到，返回 None 由调用方保留 null。"""
    try:
        with open("/proc/self/status", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("VmRSS:"):
                    n_kb = int(line.split()[1])
                    return round(n_kb / n_kb_per_mib, 1)
    except OSError:
        return None
    return None


def op_unload(session: Any, req: Dict[str, Any]) -> List[Dict[str, Any]]:
    spec = str(req.get("model") or "")
    if not spec:
        raise ValueError("请求缺 model")
    released = session.unload(spec, adapter=str(req.get("adapter") or ""))
    return [{"done": {
        "n_rows": 1 if released else 0, "n_skipped": 0, "n_errors": 0,
        "elapsed_sec": 0.0, "peak_alloc_gib": None,
        "device": session.known_device, "dtype": None, "seed": None,
        "model_digest": None, "ir_digest": {}, "ir_missing": [],
        "hits": {}, "n_forward": 0, "level": "l1",
        "unloaded": released, "resident": session.resident(), "rss_mib": _rss_mib(),
    }}]
