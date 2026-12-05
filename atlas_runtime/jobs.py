"""atlas_runtime.jobs -- **跑批的公共逻辑**（以前 12 个脚本各抄一遍的那部分）

收进这一层的东西：
  * 显存守限（超了**跳过该行**，不硬杀别人的进程；读不到占用率 ⇒ **显式失败**，
    不返回 0.0 让守限永远不触发）
  * 行迭代 + 逐行错误记账（不吞异常）
  * **形状感知的聚合**（1D/2D/3D 都对；轴标签只是元信息，索引按展平位置）
  * 快照落盘（先过 bundle 自检 **再过 schema**，不过就拒收）

**两种值走两条路**（离散身份与连续量不混）：
  * **量**（默认）：跨行按展平下标求均值（形状必须一致，不一致记 shape_drift，
    不静默错位）；口径由调用方显式加 `mean_over_rows(...)`。
  * **逐样本记录**（`bundle.meta['aggregation_scope'] == 'per_sample'`）：
    **绝不平均**。记录的离散身份（sample_id / layer / batch_index /
    query_position / key_position / rank）跨行按展平下标求均值会算出
    1.5 这种非整数身份（外部审查实测：两条输入合批后 key 位置编号出现 94/300
    个非整数）⇒ 按样本逐份留存，key 加 `@<sample_id>` 后缀（与 condition
    探针的 `abl.*@<cond>` 同约定），口径显式写成 `per_sample(...)`。
    同一 (key, sample_id) 被加两次 ⇒ 身份冲突，报错（不覆盖、不平均）。

用法::

    from atlas_runtime.jobs import Aggregator, run_rows, write_snapshot
    agg = Aggregator()
    def one(row):
        return [bundle1, bundle2]
    res = run_rows(rows, one, guard_pct=92.0)
    for b in agg.finalize():
        ...
"""
from __future__ import annotations

import os
import time
import traceback
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from .contract import (Axis, Bundle, Caliber, Provenance, Snapshot,
                     ESTIMATOR_DIGEST_KEY)

# 逐样本记录的聚合口径标记（probe 写在 bundle.meta 里；聚合器只认这一个值）
PER_SAMPLE_SCOPE = "per_sample"


def _estimator_digest(caliber: Caliber) -> str:
    """口径声明的估计器定义摘要（没有声明就是空串 ⇒ 与「另一个空串」仍算一致）。

    空串只用于比较，不会写进产物：没盖章的口径保持 name_only，由比较链路降为 undetermined。
    """
    return str((caliber.extra or {}).get(ESTIMATOR_DIGEST_KEY) or "")


# --------------------------------------------------------------------- 设备


class DeviceUnavailable(RuntimeError):
    """设备占用率读不到（torch/DCU 故障）⇒ 显存守限失效，**不是 0%**。

    以前这里是 ``except Exception: return 0.0``：故障被变成一个让守限
    永远不触发的假数字（守限读到「设备空闲」）。真实读到 0% 与读不到
    必须分开 ⇒ 读不到时显式失败，调用方不许拿 0.0 放行。

    结构化字段（原因里点名字段与出处）：
      * ``reason``：读不到的原因（原始异常类型 + 文本）
      * ``source``：出处（读这个数的调用）
    """

    def __init__(self, reason: str, *, source: str = "torch.cuda.mem_get_info"):
        super().__init__(
            "设备占用率读不到（%s；出处 %s）——不是 0%%，显存守限失效，本次运行显式失败"
            % (reason, source))
        self.reason = reason
        self.source = source


def device_used_pct(device: str = "cuda") -> Optional[float]:
    """设备占用率（与既有实现同口径）；**读不到不是 0%**。

    三种结果严格分开：
      * ``float``：真实读到的百分比（含真实的 0.0 —— 设备确实空着）
      * ``None``：该设备没有显存可读（cpu）⇒ 显存守限不适用
      * 抛 :class:`DeviceUnavailable`：该读却没读到（torch/DCU 故障）
        ⇒ 守限失效，调用方必须显式失败（不猜、不补 0）
    """
    # 没有显存可读的设备名单（内联在唯一消费方：模块级字符串元组会被源码闸按
    # PY-4 记成算子名表；它是设备词表，不是算术分派器）。cpu 上没有显存占用率
    # 这个量——不是设备空着，与「读到 0%」是两件事。
    if str(device or "").split(":")[0].strip().lower() in ("cpu", "none", ""):
        return None
    try:
        import torch
        n_free, n_total = torch.cuda.mem_get_info()
    except Exception as e:
        raise DeviceUnavailable("%s: %s" % (type(e).__name__, e)) from e
    if not n_total:
        raise DeviceUnavailable("mem_get_info 返回 total=%r（无法算占比）" % (n_total,))
    n_used = n_total - n_free
    return n_used / n_total * 100.0


def err_str(e: Exception) -> str:
    import traceback as _tb
    tb = _tb.format_exc(limit=3).strip().splitlines()
    return "%s: %s | %s" % (type(e).__name__, e, tb[-1] if tb else "")


# --------------------------------------------------------------------- 聚合
class Aggregator:
    """逐行 bundle ⇒ 一个快照的 bundle 集合（**形状感知**）。

    设计要点：单元键用**展平下标**，不拿轴标签去凑笛卡尔积
    ⇒ 1D/2D/3D/非矩形都能聚合（以前 3D 矩阵会整块丢掉）。

    **但展平下标只对「量」成立**：一旦 bundle 带
    `meta['aggregation_scope'] == 'per_sample'`（逐样本记录，值是离散身份
    + 绑定在同一记录上的连续量），展平下标 i 在第 1 行与第 2 行指的是
    **不同样本的不同记录**，求均值等于把身份搅成非整数 ⇒ 改走
    `_add_record`：逐样本留存，key 加 `@<sample_id>`，口径写 `per_sample(...)`。
    """

    def __init__(self) -> None:
        self.cells: Dict[str, Dict[int, List[float]]] = {}
        self.axes: Dict[str, Dict[str, Axis]] = {}
        self.kinds: Dict[str, str] = {}
        self.units: Dict[str, str] = {}
        self.metas: Dict[str, Dict[str, Any]] = {}
        self.shapes: Dict[str, Tuple[int, ...]] = {}
        # 每个 key 参与聚合的各位**声明过的**口径（合成时用它，不造空口径）
        self.calibers: Dict[str, List[Caliber]] = {}
        # 逐样本留存的记录：key → sample_id → bundle（**不求均值**）
        self.records: Dict[str, Dict[str, Bundle]] = {}

    @staticmethod
    def _merged_caliber(key: str, declared: List[Caliber], metas: Dict[str, Any]) -> Caliber:
        """把参与聚合的各位**声明过的**口径合成一份，替代从前发出去的空 `Caliber()`。

        不改数学（逐格均值照原样），只是不再编造来源：身份取第一份声明，
        `n = Σ` 各份声明的行数；后面某位与第一份在 estimator / rowset / scope / aggregation
        上不一致时，写进 `meta["caliber_drift"]` 点名 —— 把不可比的读数混成一个数并不说，
        才是真正要防的事（`Caliber` 五个字段在 Rust 侧都是必填，见 `contract/core.py`）。
        """
        first = declared[0]
        merged = replace(first, n=sum(int(item.n) for item in declared))
        drift = {"%s: %s≠%s" % (name, getattr(first, name), getattr(item, name))
                 for item in declared[1:]
                 for name in ("estimator", "rowset", "scope", "aggregation")
                 if getattr(item, name) != getattr(first, name)}
        # 名字相同但**定义摘要**不同 ⇒ 就是 §2.3 说的「同名不同义被当成可比」：点名它，
        # 不静默合成一个数；摘要来自 `atlas formula list --json`，这里不自行比较定义体。
        drift |= {"estimator_digest: %s≠%s" % (_estimator_digest(first), _estimator_digest(item))
                  for item in declared[1:]
                  if _estimator_digest(item) != _estimator_digest(first)}
        if drift:
            metas.setdefault("caliber_drift", []).extend(sorted(drift))
        return merged

    def add(self, b: Bundle) -> None:
        import numpy as np

        if str((b.meta or {}).get("aggregation_scope") or "") == PER_SAMPLE_SCOPE:
            self._add_record(b)
            return
        v = np.asarray(b.value, dtype=np.float64)
        key = b.key
        if key not in self.cells:
            self.cells[key] = {}
            self.axes[key] = {k: Axis(ax.name, list(ax.labels)) for k, ax in (b.axes or {}).items()}
            self.kinds[key] = b.kind
            self.units[key] = b.unit
            self.metas[key] = dict(b.meta or {})
            self.shapes[key] = tuple(v.shape)
            self.calibers[key] = []
        shape = self.shapes[key]
        if tuple(v.shape) != shape:
            # 形状变了（不该发生）⇒ 记进 meta，不静默错位
            self.metas[key].setdefault("shape_drift", []).append(
                "%s→%s" % (shape, tuple(v.shape)))
            return
        self.calibers[key].append(b.caliber)
        cell = self.cells[key]
        flat = v.reshape(-1)
        for i in range(flat.size):
            cell.setdefault(i, []).append(float(flat[i]))

    def _add_record(self, b: Bundle) -> None:
        """逐样本留存一份记录 bundle（离散身份 + 绑定在其上的连续量）。

        **不猜身份**：缺 `meta.sample_id` 直接报错——样本身份是记录的离散字段，
        不能补默认值、不能按行号替身。
        **不覆盖**：同一 (key, sample_id) 加两次 = 身份冲突，报错。
        """
        sid = str((b.meta or {}).get("sample_id") or "")
        if not sid:
            raise ValueError(
                "逐样本记录 %r 缺 meta.sample_id（离散身份不允许推断：不猜、不补默认值）" % b.key)
        slot = self.records.setdefault(b.key, {})
        if sid in slot:
            raise ValueError(
                "记录 %r 的样本 %r 被加了两次（同一 key+样本身份冲突：不覆盖、不平均）"
                % (b.key, sid))
        cal = replace(b.caliber)
        inner = str(cal.aggregation or "?")
        if not inner.startswith(PER_SAMPLE_SCOPE):
            cal.aggregation = "%s(%s)" % (PER_SAMPLE_SCOPE, inner)
        cal.extra = dict(cal.extra or {})
        cal.extra["sample_id"] = sid
        slot[sid] = replace(b, caliber=cal, meta=dict(b.meta or {}))

    def finalize(self) -> List[Bundle]:
        """聚合成 bundle 列表（全 NaN 的量**不产出** ⇒ 没有这个量就不占位）。

        逐样本记录在均值类 bundle 之后输出：key = `<原 key>@<sample_id>`，
        caliber.aggregation 显式是 `per_sample(...)`，`caliber.extra.n_samples`
        记这份 key 一共有几份留存（跨样本聚合的口径字段，不是隐式均值）。
        """
        import numpy as np

        out: List[Bundle] = []
        for key in sorted(self.cells):
            shape = self.shapes[key]
            arr = np.full(shape, np.nan, dtype=np.float64)
            any_val = False
            for i, vals in self.cells[key].items():
                if not vals:
                    continue
                v = float(np.nanmean(vals))
                if v == v:
                    any_val = True
                arr.reshape(-1)[i] = v
            if not any_val:
                continue
            kind = self.kinds[key]
            out.append(Bundle(key=key, value=arr, kind=kind, axes=self.axes[key],
                              caliber=self._merged_caliber(key, self.calibers[key],
                                                           self.metas[key]),
                              provenance=Provenance(),
                              unit=self.units[key], meta=self.metas[key]))
        for key in sorted(self.records):
            samples = self.records[key]
            for sid in sorted(samples):
                b = samples[sid]
                b.key = "%s@%s" % (key, sid)
                b.caliber.extra["n_samples"] = len(samples)
                b.meta["n_samples"] = len(samples)
                out.append(b)
        return out


# --------------------------------------------------------------------- 行迭代
@dataclass
class RowRun:
    rows_used: int = 0
    skipped: List[Dict[str, Any]] = field(default_factory=list)
    errors: List[Dict[str, Any]] = field(default_factory=list)
    per_row: List[Dict[str, Any]] = field(default_factory=list)
    elapsed: float = 0.0
    # None = 读不到（torch 缺失/损坏）⇒ 不出假数字；0.0 = 真实没有 CUDA 分配
    peak_alloc_gib: Optional[float] = None
    # 显存守限状态：active / not_applicable:<设备>（没有显存可守）
    vram_guard: str = "active"

    def summary(self) -> Dict[str, Any]:
        return {"n_rows_used": self.rows_used, "n_skipped": len(self.skipped),
                "n_errors": len(self.errors), "elapsed_sec": round(self.elapsed, 1),
                "peak_alloc_gib": (round(self.peak_alloc_gib, 2)
                                   if self.peak_alloc_gib is not None else None),
                "vram_guard": self.vram_guard}


def run_rows(rows: Sequence[Dict[str, Any]],
             fn: Callable[[Dict[str, Any]], Iterable[Bundle]],
             *,
             agg: Optional[Aggregator] = None,
             guard_pct: float = 92.0,
             on_row: Optional[Callable[[Dict[str, Any], List[Bundle]], None]] = None,
             device: str = "cuda") -> RowRun:
    """跑一批行：守限跳过、逐行记账、逐行聚合。**异常不吞**（进 errors）。

    守限读不到设备占用率（torch/DCU 故障）⇒ 抛 :class:`DeviceUnavailable`
    （显式失败）：拿 0.0 放行等于把守限关掉，那正是本函数要防的事。
    """
    agg = agg if agg is not None else Aggregator()
    res = RowRun()
    t0 = time.time()
    try:
        import torch
    except Exception:
        torch = None
    for row in rows:
        used = device_used_pct(device)
        if used is None:
            # 没有显存可守（cpu）：守限不适用，明确记下来（不装作「守过了」）
            res.vram_guard = "not_applicable: 设备 %r 没有显存可读" % (device,)
        elif used > guard_pct:
            res.skipped.append({"id": row.get("id"),
                                "reason": "vram_guard: 设备占用 %.1f%% > 守限 %.1f%%" % (used, guard_pct)})
            continue
        try:
            bundles = list(fn(row))
            for b in bundles:
                agg.add(b)
            res.rows_used += 1
            if on_row is not None:
                on_row(row, bundles)
        except Exception as e:
            res.errors.append({"id": row.get("id"), "error": err_str(e)})
    res.elapsed = time.time() - t0
    if torch is not None:
        try:
            res.peak_alloc_gib = torch.cuda.max_memory_allocated() / 2 ** 30
        except Exception:
            # 读不到就留 None（summary 出 null）—— 不写 0.0 假峰值
            pass
    return res


# --------------------------------------------------------------------- 落盘
def write_snapshot(out: str, bundles: Sequence[Bundle], *, snapshot_id: str = "",
                   model: Optional[Dict[str, Any]] = None,
                   caliber: Optional[Caliber] = None,
                   provenance: Optional[Provenance] = None,
                   enforce_schema: bool = True) -> Dict[str, Any]:
    """写一个快照目录：**先过 bundle 自检，再过 schema**，不过就拒收。"""
    from .schema import validate as schema_validate
    os.makedirs(out, exist_ok=True)
    snap = Snapshot(out, snapshot_id or os.path.basename(out.rstrip("/")), model or {})
    rejected: List[str] = []
    for b in bundles:
        if caliber is not None and not b.caliber.estimator:
            b.caliber = caliber
        if provenance is not None and not b.provenance.script:
            b.provenance = provenance
        errs = b.validate()
        if errs:
            rejected.append("%s: %s" % (b.key, "; ".join(errs)))
            continue
        try:
            snap.put(b)
        except Exception as e:
            rejected.append("%s: %s" % (b.key, e))
    if enforce_schema:
        # 逐个判、逐个删：不能一边遍历一边改字典（RuntimeError）。
        for b in list(snap.bundles.values()):
            errs = schema_validate("bundle", b.to_dict())
            if errs:
                rejected.append("%s: schema %s" % (b.key, "; ".join(errs[:3])))
                del snap.bundles[b.key]
    man = snap.save()
    return {"manifest": man, "n_bundles": len(snap.bundles), "rejected": rejected}
