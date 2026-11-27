# -*- coding: utf-8 -*-
"""有界捕获存储：``stats_only`` 路径只保留标量摘要，预算超限按“最旧优先”淘汰。

关键保证（测试要证明的）：

* ``CapturePolicy.STATS_ONLY`` 下，存储里**绝不出现张量**，只有 ``dict`` 里的标量；
* 超预算时**不抛** ``MemoryError``，而是淘汰最旧条目，并把结果、淘汰量、原因
  装在 :class:`Captured` 里返回（dropped 是数据，不是异常）；
* 单个值本身就大于预算时，用 ``reason`` 显式说明“无法存放”，值置 ``None``。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .. import ir_fold
from .contracts import CapturePolicy

__all__ = ["Captured", "CaptureStore"]


@dataclass
class Captured:
    """一次 ``put`` 的结果。

    * ``value``：实际存进去的值；``stats_only`` 是摘要 ``dict``，其它策略是张量；
      放不下（单值超预算）时为 ``None``；
    * ``dropped``：本次为腾空间而淘汰掉的 key 列表（按淘汰顺序）；
      覆盖同一 key 且旧条目占字节时记为 ``"overwrite:<key>"``；
    * ``reason``：``None`` 表示正常；``"evicted"`` 表示为了存入本值淘汰了旧条目；
      ``"oversized"`` 表示本值自身超过预算、未存入；``"dropped"`` 表示空值。
    """

    value: Any = None
    dropped: List[str] = field(default_factory=list)
    reason: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.reason not in ("oversized", "dropped")


@dataclass
class _Entry:
    value: Any
    bytes: int
    sequence: int


class CaptureStore:
    """按字节预算约束的捕获存储；默认策略只留标量摘要。"""

    def __init__(self, *, max_bytes: int = 64 * 1024 * 1024):
        self.max_bytes = int(max_bytes)
        self._items: Dict[str, _Entry] = {}
        self._bytes = 0
        self.sequence = 0
        self.dropped_total = 0

    # ---------------------------------------------------------------- 查询
    @property
    def bytes_used(self) -> int:
        return self._bytes

    @property
    def keys(self) -> List[str]:
        """按键的存入顺序（最旧在前）返回 key。"""
        return list(self._items)

    def __len__(self) -> int:
        return len(self._items)

    def __contains__(self, key: str) -> bool:
        return key in self._items

    def get(self, key: str, default: Any = None) -> Any:
        item = self._items.get(key)
        return default if item is None else item.value

    def stats(self) -> Dict[str, Dict[str, Any]]:
        """每个 key 的**最新摘要**（无张量）；张量条目只报形状/类型/字节数。"""
        return {key: self._summarize(entry) for key, entry in self._items.items()}

    def summary(self) -> Dict[str, Any]:
        """存储自身的使用情况（字节数、条目数、累计淘汰数）。"""
        return {"keys": len(self._items), "bytes": self._bytes,
                "max_bytes": self.max_bytes, "dropped_total": self.dropped_total}

    @staticmethod
    def _summarize(entry: _Entry) -> Dict[str, Any]:
        import torch
        value = entry.value
        if isinstance(value, dict):
            return dict(value)
        if isinstance(value, torch.Tensor):
            return {"shape": list(value.shape), "dtype": str(value.dtype),
                    "device": str(value.device), "numel": int(value.numel()),
                    "bytes": entry.bytes, "sequence": entry.sequence}
        return {"value": value, "bytes": entry.bytes, "sequence": entry.sequence}

    # ---------------------------------------------------------------- 写入
    def _tensor_bytes(self, value: Any) -> int:
        """张量占用的字节数（非张量为 0；摘要字典也不计预算）。"""
        import torch
        return int(value.numel() * value.element_size()) if isinstance(value, torch.Tensor) else 0

    def put(self, key: str, value: Any, policy: CapturePolicy = CapturePolicy.STATS_ONLY,
            ) -> Captured:
        """存入一个值；超预算时按最旧优先淘汰，不抛异常。

        ``stats_only`` 先在存储之外把张量折成摘要，再入账（摘要字节记 0）。
        """
        import torch
        self.sequence += 1
        seq = self.sequence
        if value is None:
            return Captured(None, [], "dropped")
        if isinstance(value, torch.Tensor):
            if policy == CapturePolicy.STATS_ONLY:
                result = self._describe(value)
            elif policy == CapturePolicy.RETAIN_GRAPH:
                result = value
            elif policy in (CapturePolicy.DETACH_CPU, CapturePolicy.DETACH_GPU):
                result = value.detach().cpu()
            else:  # PINNED_CPU
                result = value.detach().to("cpu", pin_memory=True)
            size = self._tensor_bytes(result)
        else:
            result, size = value, 0

        dropped: List[str] = []
        evicted = False
        if size > self.max_bytes:
            # 单个值就超出预算：不淘汰别的东西，也不假装存下。
            return Captured(None, [], "oversized")
        # 覆盖同一 key：旧条目腾出的字节先归还，并如实记一笔替换。
        old = self._items.pop(key, None)
        if old is not None:
            self._bytes -= old.bytes
            if old.bytes:
                dropped.append("overwrite:%s" % key)
        if size and self._bytes + size > self.max_bytes:
            # 仍装不下：按最旧优先继续淘汰（刚腾出来的位置不在候选里）。
            victims = self.evict_until(self.max_bytes - size)
            dropped += victims
            evicted = bool(victims)
        self._items[key] = _Entry(result, size, seq)
        self._bytes += size
        return Captured(result, dropped, "evicted" if evicted else None)

    @staticmethod
    def _describe(value: torch.Tensor) -> Dict[str, Any]:
        """张量摘要：mean / std 是 L2 ⇒ 一份 IR 文档交 Rust 公式求值（PY-1）。

        ``data/summary_formulas.json`` 的 ``folds`` 登记了每条量用库里哪条公式、
        实参名与形状（mean ⇒ estimator_mean、std ⇒ population_std / column）。
        Python 只做 detach + 形状事实，不算数；求值失败由 ir_fold 抛错，不降级。
        """
        flat = value.detach().float()
        numel = int(flat.numel())
        if numel == 0:
            mean = std = None
        else:
            folded = ir_fold.fold_tensor(flat.tolist(), ["mean", "std"])
            mean = float(folded["mean"]["value"])
            std = float(folded["std"]["value"])
        return {"shape": list(value.shape), "dtype": str(value.dtype),
                "device": str(value.device), "numel": numel,
                "mean": mean, "std": std}

    # ---------------------------------------------------------------- 淘汰
    def evict_until(self, limit_bytes: int) -> List[str]:
        """一直淘汰最旧条目，直到 ``bytes_used <= limit_bytes``；返回被淘汰的 key。"""
        dropped: List[str] = []
        limit = int(limit_bytes)
        while self._items and self._bytes > limit:
            key = next(iter(self._items))
            entry = self._items.pop(key)
            self._bytes -= entry.bytes
            dropped.append(key)
        self.dropped_total += len(dropped)
        return dropped

    # ---------------------------------------------------------------- 清理
    def clear(self) -> None:
        self._items.clear()
        self._bytes = 0

    def pop(self, key: str, default: Any = None) -> Any:
        item = self._items.pop(key, None)
        if item is None:
            return default
        self._bytes -= item.bytes
        return item.value
