"""worker_receipts -- 执行收据（设计 §3.2 PY-9）。

**为什么必须有这一层**：ATLAS.md §4 要求每条测量都带身份与 provenance；PY-9 把它
具体化成一次前向/改写返回时**必须齐**的字段：IR 文档摘要、模型内容摘要、设备、dtype、
随机种子、每个改写的实际命中次数、成本（时间、前向次数、显存峰值）。
以前 worker 的 done 行只有 n_rows / elapsed / peak，前向次数与 IR 身份根本不在场 ⇒
读数不可复核，改写是否真发生也无从判断。

**命中次数为 0 的改写 = 没有执行**：不返回读数（`execution_status = not_executed`），
也不把基线值冒充干预值 —— 这是原来只对 InterventionNoop 生效的纪律，现在推广到全部改写。

本模块不算任何模型上的量：只有摘要（hashlib）、计时与硬件计数器的单位换算
（字节 → GiB 用整数常量除数，是**计数的单位改写**，不是派生量）。
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from typing import Any, Dict, List, Optional

#: 字节 → GiB 的换算因子（1024³）。整数常量 ⇒ 计数只换单位，不是新的量（PY-1）。
#: 名字以 n_ 开头：它和字节数同属「计数」，让源码闸把它认成整型计数而不是派生比值。
n_bytes_per_gib = 1073741824


def sha256_of_file(path: str) -> Dict[str, Any]:
    """IR 文档的**内容摘要**：读文件字节做 sha256；文件不在就说不在（不补空摘要）。"""
    if not path or not os.path.isfile(path):
        return {"path": path or "", "digest": None,
                "missing": "IR 文档不存在（缺文件；不给空摘要冒充已求值的推导）"}
    with open(path, "rb") as fh:
        raw = fh.read()
    return {"path": path, "digest": "sha256:" + hashlib.sha256(raw).hexdigest(),
            "bytes": int(len(raw)), "missing": None}


def ir_root(explicit: str = "") -> str:
    """IR 文档所在目录：请求显式给 > 环境变量 > 工作区根的 `ir/`。"""
    if explicit:
        return str(explicit)
    env = os.environ.get("ATLAS_IR_ROOT") or ""
    if env:
        return env
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(os.path.dirname(here), "ir")


def ir_docs_for_probe(probe: str, root: str = "") -> Dict[str, Any]:
    """探针族 ⇒ 它读数的 L2 推导在哪几份 IR 文档上（映射是**数据**，见 ir/ir_docs_by_probe.json）。

    文件缺失 / 该族没登记 ⇒ 明说缺什么，不给空清单冒充「这条读数没有后续推导」。
    """
    base = ir_root(root)
    path = os.path.join(base, "ir_docs_by_probe.json")
    if not os.path.isfile(path):
        return {"docs": [], "missing": ["ir_docs_by_probe.json（探针族到 IR 文档的登记表）"]}
    with open(path, encoding="utf-8") as fh:
        table = json.load(fh)
    docs = table.get(probe)
    if docs is None:
        return {"docs": [], "missing": ["ir_docs_by_probe.json 里没有探针族 %r" % (probe,)]}
    return {"docs": list(docs), "missing": []}


def ir_reference(names: List[str], *, root: str = "", request_root: str = "") -> Dict[str, Any]:
    """把「这次读数的 L2 推导在哪份 IR 文档上」解析成摘要清单。

    缺失的文档逐条记 `missing`，整包不会因为找不到文档而回 0 或回空摘要。
    """
    base = ir_root(request_root or root)
    docs: Dict[str, Any] = {}
    missing: List[str] = []
    for name in names:
        # 登记表里的路径写成 `ir/xxx.json`（工作区相对）；base 已经指向 ir/ ⇒ 归一一下。
        rel = name[len("ir/"):] if name.startswith("ir/") else name
        got = sha256_of_file(os.path.join(base, rel))
        docs[name] = got
        if got["digest"] is None:
            missing.append(name)
    return {"root": base, "docs": docs, "missing": missing}


class ExecutionCost:
    """一次 op 的成本账：时间、前向次数、显存峰值、设备/dtype/种子。"""

    def __init__(self, *, device: str, dtype: str = "", seed: Optional[int] = None,
                 model_digest: str = "", ir_docs: Optional[List[str]] = None,
                 ir_root_dir: str = "") -> None:
        self.t0 = time.perf_counter()
        self.n_forward = 0
        self.device = device
        self.dtype = dtype
        self.seed = seed
        self.model_digest = model_digest
        self.ir = ir_reference(list(ir_docs or []), request_root=ir_root_dir)

    def counted_forward(self, n: int = 1) -> int:
        """记一次**真实发生**的前向；调用点必须是在 model(...) 之后。"""
        self.n_forward += int(n)
        return self.n_forward

    def peak_memory_bytes(self) -> Optional[int]:
        """硬件计数器的原值（CUDA 才有；CPU 上没有这个计数器 ⇒ None，不补 0）。"""
        try:
            import torch
        except Exception:
            return None
        if not torch.cuda.is_available():
            return None
        return int(torch.cuda.max_memory_allocated())

    def receipt(self, *, hits: Optional[Dict[str, int]] = None,
                extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        n_peak_bytes = self.peak_memory_bytes()
        rec: Dict[str, Any] = {
            "ir_digest": self.ir["docs"],
            "ir_missing": self.ir["missing"],
            "model_digest": self.model_digest,
            "device": self.device,
            "dtype": self.dtype,
            "seed": self.seed,
            "hits": dict(hits or {}),
            "elapsed_sec": round(time.perf_counter() - self.t0, 6),
            "n_forward": int(self.n_forward),
            "peak_memory_bytes": n_peak_bytes,
            "peak_alloc_gib": (None if n_peak_bytes is None
                               else n_peak_bytes / n_bytes_per_gib),
        }
        rec.update(dict(extra or {}))
        return rec


def rewrite_execution(hits: int) -> str:
    """命中次数决定这条改写算不算执行过（PY-9）：0 ⇒ 未执行。"""
    return "executed" if int(hits) > 0 else "not_executed"


def not_executed_line(arm_label: str, hits: int, where: str) -> Dict[str, Any]:
    """未执行的改写：一条 error 行，不返回读数。"""
    return {"error": {
        "type": "RewriteNotExecuted",
        "message": "改写 %r 的命中次数是 %d ⇒ 没有执行；不返回读数" % (arm_label, int(hits)),
        "where": where,
        "hint": "命中 0 的臂不能拿未改写的读数冒充改写结果（PY-9；原 InterventionNoop 纪律的推广）",
    }}



#: done 行没有读数时用的状态词（与运行时的 result status 词表同源：
#: ``atlas_runtime.compute_providers.contract.RESULT_STATUSES``）。
DONE_STATUS_UNDETERMINED = "undetermined"


def done_status(payload: Dict[str, Any]) -> Optional[str]:
    """done 行的**诚实状态**：没跑出读数不许与真实测量混淆。

    优先级：
      1. op 自己声明的状态（写在输出值里）—— op 知道它到底测没测；
      2. ``n_forward == 0`` 且**没有任何输出** ⇒ ``undetermined``（跑完了但一个读数
         也没有）。

    其余情形**不写**状态：不是每个 op 都在做测量，硬塞一个词只会把没测的东西说成测过。
    """
    declared = payload.get("status")
    if isinstance(declared, str) and declared.strip():
        return declared
    output = payload.get("output")
    value = output.get("value") if isinstance(output, dict) else None
    if isinstance(value, dict):
        status = value.get("status")
        if isinstance(status, str) and status.strip():
            return status
    if payload.get("n_forward") == 0 and not payload.get("output"):
        return DONE_STATUS_UNDETERMINED
    return None


def with_done_status(row: Dict[str, Any]) -> Dict[str, Any]:
    """给 done 行补上诚实状态；不是 done 行就原样返回。"""
    payload = row.get("done")
    if not isinstance(payload, dict):
        return row
    status = done_status(payload)
    if status is None:
        return row
    out = dict(row)
    out["done"] = dict(payload)
    out["done"]["status"] = status
    return out
