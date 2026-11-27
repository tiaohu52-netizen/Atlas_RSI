# -*- coding: utf-8 -*-
"""在线统计汇：常量内存的逐节点 / 逐窗口摘要。

设计约束（与整个 nodes 层一致）：

* **纯 Python + ``math``**，不依赖 numpy，也不需要 GPU；
* **常量内存**：每个 (node, window) 只保留 ``n / mean / m2 / min / max`` 几个标量，
  永远不保存激活值本身；
* **窗口语义**：窗口长度取自 :class:`~atlas_runtime.nodes.contracts.NodeSpec.window`。
  因为窗口大小是节点规格的一部分，而事件流里只带 ``node_id``，所以窗口计数在
  :class:`StreamingObserver` 内部按 ``node_id`` 维护（每个节点一个 ``window``）。

均值/方差用 Welford 在线算法；梯度范数平方用 **Kahan 补偿求和**，
避免长序列下朴素累加的相对误差随步数漂移。
"""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, Optional

from .. import ir_eval, ir_fold
from .contracts import ObservationEvent

__all__ = [
    "OnlineMoments",
    "WindowStats",
    "WindowedStats",
    "KahanSum",
    "GradientMoments",
    "StreamingObserver",
]


def _fold_norms(items):
    """平方和 ⇒ 范数 / 均方根：**一份 IR 文档**交 Rust 公式求值（PY-1）。

    ``data/summary_formulas.json`` 的 ``online_folds`` 登记了这两条量的公式与实参：
    ``norm`` ⇒ ``scalar_sqrt``、``rms`` ⇒ ``root_mean_of_sum_sq(sum_sq, n)``。
    ``items = [(key, norm_sq, elements)]``；``elements == 0`` ⇒ 除数这个事实缺失，
    rms 记 ``None`` 而不补 0 / 不猜。Python 只把已求得的标量接上 IR 端口。
    """
    if not items:
        return {}
    inputs, nodes, outputs = [], [], []
    for idx, (_key, norm_sq, elements) in enumerate(items):
        ref = "s%d" % idx
        inputs.append((ref, "scalar", float(norm_sq), "measurement"))
        nodes.append(ir_fold.node("n%d" % idx, "scalar_sqrt", [("x", ref)], "scalar"))
        outputs.append(("o.n%d" % idx, "n%d" % idx, "norm"))
        if elements > 0:
            nref = "c%d" % idx
            inputs.append((nref, "scalar", float(elements), "measurement"))
            nodes.append(ir_fold.node("r%d" % idx, "root_mean_of_sum_sq",
                                      [("sum_sq", ref), ("n", nref)], "scalar"))
            outputs.append(("o.r%d" % idx, "r%d" % idx, "rms"))
    doc = ir_fold.document(
        "ir.fold.online.norms", inputs, nodes, outputs,
        meta={"why": "data/summary_formulas.json online_folds",
              "formulas": ["atlas.scalar_sqrt", "atlas.root_mean_of_sum_sq"]})
    result = ir_fold.run_document(doc)
    out = {}
    for idx, (key, _sq, elements) in enumerate(items):
        out[key] = {
            "norm": float(result["o.n%d" % idx]["value"]),
            "rms": float(result["o.r%d" % idx]["value"]) if elements > 0 else None,
        }
    return out


class OnlineMoments:
    """数值稳定的在线均值/方差（Welford），常量内存。"""

    __slots__ = ("n", "mean", "m2", "min", "max")

    def __init__(self) -> None:
        self.n = 0
        self.mean = 0.0
        self.m2 = 0.0
        self.min: Optional[float] = None
        self.max: Optional[float] = None

    def update(self, value: float) -> None:
        """并入一个新样本（非有限值被忽略，避免污染统计）。"""
        value = float(value)
        if not math.isfinite(value):
            return
        self.n += 1
        delta = value - self.mean
        self.mean += delta / self.n
        self.m2 += delta * (value - self.mean)
        self.min = value if self.min is None else min(self.min, value)
        self.max = value if self.max is None else max(self.max, value)

    @property
    def variance(self) -> Optional[float]:
        """总体方差（除以 n，而不是 n-1）；无样本时为 ``None``。

        `m2 / n` 是 L2：交公式库 ``population_variance``（PY-1），Python 只交平方和与计数。
        """
        if not self.n:
            return None
        return float(ir_eval.evaluate("population_variance",
                                       [("sum_sq", self.m2, "scalar"),
                                        ("n", self.n, "scalar")],
                                       out_unit="scalar"))

    @property
    def std(self) -> Optional[float]:
        """总体标准差；无样本时为 ``None``。

        开方同样是 L2：交公式库 ``scalar_sqrt``（PY-1）。
        """
        var = self.variance
        if var is None:
            return None
        return float(ir_eval.evaluate("scalar_sqrt", [("x", var, "scalar")],
                                       out_unit="scalar"))

    def snapshot(self) -> Dict[str, Any]:
        """导出摘要；空统计的数值字段是 ``None``（缺失就是缺失），不是 0。"""
        return {"n": self.n,
                "mean": self.mean if self.n else None,
                "variance": self.variance,
                "min": self.min,
                "max": self.max}


class WindowStats:
    """一个节点的**一个窗口**内的累加器：窗口样本数 + Welford 矩。"""

    __slots__ = ("window", "n_window", "moments")

    def __init__(self, window: Optional[int] = None) -> None:
        self.window = window
        self.n_window = 0
        self.moments = OnlineMoments()

    def update(self, value: float) -> bool:
        """并入样本；返回本窗口是否已满（调用方据此 flush）。"""
        before = self.moments.n
        self.moments.update(value)
        if self.moments.n == before:  # 非有限值被忽略，不算窗口样本
            return False
        self.n_window += 1
        if self.window is None:
            return False
        return self.n_window >= int(self.window)

    def snapshot(self) -> Dict[str, Any]:
        return {"window": self.window, "n_window": self.n_window,
                "n": self.moments.n, "mean": self.moments.mean if self.moments.n else None,
                "variance": self.moments.variance,
                "min": self.moments.min, "max": self.moments.max}


class WindowedStats:
    """某个节点（或某个梯度分组）的**全部窗口**摘要，内存 O(1)。

    ``total`` 是全生命周期的矩；``windows`` 只保留**已结束**窗口的摘要列表。
    列表长度由 ``window`` 决定，与样本总数无关（``window=None`` 时永不开窗，
    只累积 ``total``）。每个窗口摘要是 7 个标量，实际内存占用 = 窗口数 × 常数。
    """

    __slots__ = ("window", "total", "current", "windows", "windows_overflow",
                 "_max_windows", "_epoch", "_pending_begin")

    def __init__(self, window: Optional[int] = 1, *, max_windows: int = 1024) -> None:
        self.window = None if window in (None, 0) else int(window)
        self.total = OnlineMoments()
        self.current = WindowStats(self.window)
        self.windows: list = []
        self.windows_overflow = 0
        self._max_windows = int(max_windows)
        self._epoch = 0              # 当前开着的窗口是第几个（从 1 开始计）
        self._pending_begin: Optional[int] = None

    @property
    def epoch(self) -> int:
        """当前（或最近一次收尾的）窗口序号；``window=None`` 时为 0。"""
        return self._epoch

    def update(self, value: float, *, begin: Optional[int] = None,
               end: Optional[int] = None) -> Optional[Dict[str, Any]]:
        """并入样本；窗口满时返回该窗口的 flush 快照（否则 ``None``）。"""
        if self.current.n_window == 0:
            self._epoch += 1 if self.window else 0
            self._pending_begin = begin
        self.total.update(value)
        full = self.current.update(value)
        if not full:
            return None
        return self._close(begin, end)

    def _close(self, begin: Optional[int], end: Optional[int]) -> Dict[str, Any]:
        snap = self.current.snapshot()
        start = self._pending_begin if self._pending_begin is not None else begin
        snap["index"] = self._epoch
        snap["begin"] = start
        if end is not None:
            snap["end"] = end
        elif start is not None:
            snap["end"] = start + self.current.n_window - 1
        else:
            snap["end"] = None
        self._pending_begin = None
        self._keep(snap)
        self.current = WindowStats(self.window)
        return snap

    def _keep(self, snap: Dict[str, Any]) -> None:
        if len(self.windows) < self._max_windows:
            self.windows.append(snap)
        else:
            # 只计数、不再保留，保持内存上界恒定（窗口数本身由此可知）。
            self.windows_overflow += 1

    def flush(self) -> Optional[Dict[str, Any]]:
        """强制收尾当前未满窗口（会话结束时用）；空窗口不产出。"""
        if not self.current.moments.n:
            return None
        return self._close(None, None)

    def snapshot(self) -> Dict[str, Any]:
        """当前状态：窗口长度、全生命周期矩、已结束窗口、未结束窗口、溢出计数。"""
        return {"window": self.window,
                "epoch": self._epoch,
                "total": self.total.snapshot(),
                "windows": [dict(w) for w in self.windows],
                "current": self.current.snapshot(),
                "windows_overflow": self.windows_overflow}


class KahanSum:
    """Kahan 补偿求和：把长序列上朴素加法的舍入误差压到可忽略。"""

    __slots__ = ("total", "compensation")

    def __init__(self) -> None:
        self.total = 0.0
        self.compensation = 0.0

    def add(self, value: float) -> None:
        value = float(value)
        if not math.isfinite(value):
            return
        y = value - self.compensation
        t = self.total + y
        self.compensation = (t - self.total) - y
        self.total = t

    def value(self) -> float:
        return self.total


class GradientMoments:
    """梯度**组范数**的在线累积器（纯 ``math``，常量内存）。

    用法::

        gm = GradientMoments()
        gm.add_group("lora", float(torch.linalg.norm(g)), elements=g.numel())
        gm.add_group("base", float(torch.linalg.norm(w)), elements=w.numel())
        gm.total()          # => {"n": 2, "norm_sq": …, "norm": √, "rms": …, "elements": …}
        gm.snapshot()       # => {"total": …, "groups": {"lora": {...}, "base": {...}}}

    * 调用方给的是**范数**，平方在这里做：``norm_sq`` 是各组范数平方之和
      （Kahan 补偿求和，长序列不漂移），``norm = √norm_sq``，
      ``rms = √(norm_sq / elements)``——与 ``torch.nn.utils.clip_grad_norm_`` 同一个口径；
      若调用方已经平方过，这里会再平方一次，所以口径只有一处定义；
    * ``snapshot()`` 逐组给出范数平方与组内矩（矩统计的是**范数序列**本身）；
    * 非有限值（NaN/Inf）被忽略，避免一步坏梯度污染整段统计。
    """

    def __init__(self) -> None:
        self._sum = KahanSum()
        self._count = 0
        self._elements = 0
        self._groups: Dict[str, KahanSum] = {}
        self._group_n: Dict[str, int] = {}
        self._group_moments: Dict[str, OnlineMoments] = {}

    def add(self, group: str, norm: float, *, elements: int = 0) -> None:
        """并入一个组范数样本和它的元素数（网格无元素数时传 0）。"""
        norm = float(norm)
        if not math.isfinite(norm):
            return
        norm_sq = norm * norm
        self._sum.add(norm_sq)
        self._count += 1
        self._elements += int(elements)
        self._groups.setdefault(group, KahanSum()).add(norm_sq)
        self._group_n[group] = self._group_n.setdefault(group, 0) + 1
        self._group_moments.setdefault(group, OnlineMoments()).update(norm)

    def add_group(self, group: str, norm: float, *, elements: int = 0) -> None:
        """别名：语义上“某个参数组本步的范数”。"""
        self.add(group, norm, elements=elements)

    def total(self) -> Dict[str, Any]:
        """全部组的范数平方 / 范数 / 均方根；空统计字段为 ``None``。"""
        if not self._count:
            return {"n": 0, "norm_sq": None, "norm": None, "rms": None,
                    "elements": 0}
        norm_sq = self._sum.value()
        folded = _fold_norms([("total", norm_sq, self._elements)])["total"]
        return {"n": self._count, "norm_sq": norm_sq,
                "norm": folded["norm"], "rms": folded["rms"],
                "elements": self._elements}

    def snapshot(self) -> Dict[str, Any]:
        """逐组快照：每组范数平方 / 范数 / 样本数 / 组内矩。"""
        groups: Dict[str, Any] = {}
        if self._groups:
            items = [("g%d" % i, self._groups[name].value(), 0)
                     for i, name in enumerate(self._groups)]
            folded = _fold_norms(items)
            for i, name in enumerate(self._groups):
                groups[name] = {"n": self._group_n[name],
                                "norm_sq": self._groups[name].value(),
                                "norm": folded["g%d" % i]["norm"],
                                "moments": self._group_moments[name].snapshot()}
        return {"total": self.total(), "groups": groups}

    def reset(self) -> None:
        """清空所有累积。"""
        self.__init__()  # noqa: PLC2801 - 纯标量状态，重初始化最直接


class StreamingObserver:
    """增量统计汇：回调只看到摘要，永远看不到激活张量。

    接口：

    * ``__call__(event)`` —— 接收 :class:`ObservationEvent`，把 ``stats['mean']``
      并入全局与按节点的分窗口统计；窗口满时调用 ``on_window(node_id, snap)``
      并记录到 ``flushes``；
    * ``flush()`` —— 返回全局逐节点摘要（兼容老调用）;
    * ``snapshot()`` —— 返回含窗口明细的完整摘要；
    * ``reset()`` —— 清空一切。

    ``window`` 可以用 ``windows={"node": 8}`` 覆盖单个节点的窗口长度；
    默认从 ``event.provenance['window']`` 读取，再退回 ``default_window``。
    """

    def __init__(self, callback: Optional[Callable[[Any], None]] = None, *,
                 default_window: int = 1,
                 windows: Optional[Dict[str, int]] = None,
                 on_window: Optional[Callable[[str, Dict[str, Any]], None]] = None,
                 max_windows: int = 1024, max_flushes: int = 1024):
        self.callback = callback
        self.on_window = on_window
        self.default_window = default_window
        self._windows = dict(windows or {})
        self._max_windows = int(max_windows)
        self._max_flushes = max(1, int(max_flushes))
        self._per_node: Dict[str, WindowedStats] = {}
        self.moments: Dict[str, OnlineMoments] = {}
        self.flushes: list = []
        self.flushes_overflow = 0

    # ------------------------------------------------------------------ 统计
    def _stats_for(self, node_id: str, event: Optional[ObservationEvent]) -> WindowedStats:
        stats = self._per_node.get(node_id)
        if stats is not None:
            return stats
        window = self._windows.get(node_id)
        if window is None and event is not None:
            window = (event.provenance or {}).get("window")
        if window is None:
            window = self.default_window
        stats = WindowedStats(window, max_windows=self._max_windows)
        self._per_node[node_id] = stats
        return stats

    def observe(self, node_id: str, mean: float, *, window=None,
                begin: Optional[int] = None, end: Optional[int] = None
                ) -> Optional[Dict[str, Any]]:
        """直接用标量喂一个样本；返回窗口 flush 快照（若窗口刚好满）。

        ``window`` 首次喂入时生效并锁进该节点的窗口长度（之后忽略）。
        """
        stats = self._per_node.get(node_id)
        if stats is None and window is not None:
            self._windows[node_id] = window
        return self._update(node_id, float(mean), None, begin, end)

    def _update(self, node_id: str, value: float, event: Optional[ObservationEvent],
                begin: Optional[int], end: Optional[int]) -> Optional[Dict[str, Any]]:
        stats = self._stats_for(node_id, event)
        snap = stats.update(value, begin=begin, end=end)
        self.moments.setdefault(node_id, stats.total)
        if snap is not None:
            self._on_flush(node_id, snap)
        return snap

    def _on_flush(self, node_id: str, snap: Dict[str, Any]) -> None:
        record = dict(snap)
        record["node_id"] = node_id
        # flush 历史也必须有界，否则长时间生成会把内存吃穿。
        if len(self.flushes) < self._max_flushes:
            self.flushes.append(record)
        else:
            self.flushes[self.flushes_overflow % self._max_flushes] = record
            self.flushes_overflow += 1
        if self.on_window is not None:
            self.on_window(node_id, record)

    def __call__(self, event: Any) -> None:
        node_id = getattr(event, "node_id", None)
        stats = getattr(event, "stats", None) or {}
        if node_id is not None and "mean" in stats and stats.get("mean") is not None:
            prov = getattr(event, "provenance", None) or {}
            begin, end = prov.get("window_begin"), prov.get("window_end")
            self._update(node_id, float(stats["mean"]), event, begin, end)
        if self.callback:
            self.callback(event)

    # ---------------------------------------------------------------- 生命周期
    def flush(self) -> Dict[str, Any]:
        """兼容旧接口：返回逐节点全生命周期摘要（不含窗口列表）。"""
        return {key: value.total.snapshot() for key, value in self._per_node.items()}

    def close_window(self, node_id: str) -> Optional[Dict[str, Any]]:
        """强制收尾某个节点当前未满窗口。"""
        stats = self._per_node.get(node_id)
        if stats is None:
            return None
        snap = stats.flush()
        if snap is not None:
            self._on_flush(node_id, snap)
        return snap

    def snapshot(self) -> Dict[str, Any]:
        """完整摘要：逐节点 total + 已结束窗口；另含梯度摘要（若已用）。"""
        return {key: value.snapshot() for key, value in self._per_node.items()}

    def reset(self) -> None:
        """清空所有节点统计、窗口列表与 flush 记录。"""
        self._per_node.clear()
        self.moments.clear()
        self.flushes.clear()
        self.flushes_overflow = 0
