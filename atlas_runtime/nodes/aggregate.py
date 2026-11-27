# -*- coding: utf-8 -*-
"""把 :class:`ObservationEvent` 流聚合成可序列化的 ``atlas.observation/1`` 文档。

与 Rust 侧契约（``crates/atlas-observe``）对齐：

* 记录字段是 ``node / op / level / port / kind / status / value / unit /
  sample_count / window / state_version / freshness / cost / reason /
  provenance / meta``，其中 ``kind`` 取 ``PortKind`` 词表
  （``primary`` / ``side`` / ``event`` / ``artifact``），``level`` 取
  ``l1`` / ``l2`` / ``l3`` / ``unknown``，``status`` 取 ``BackendStatus``
  词表（``ok`` / ``missing`` / ``needs_backend`` / ``error`` / ``undetermined``）
  加上本层自己的 ``dropped``；
* **缺失是数据、不是 0**：没有测量值时状态是 ``missing``，``value`` / ``unit``
  留 ``None``，``sample_count`` 留 ``None``，绝不补 0；
* **未知不折叠**：事件里出现没见过的 ``status``（含 ``partial`` 之类）一律记
  ``needs_backend``，并把原文放进 ``reason``；``ok`` 却没有任何测量载荷时降级为
  ``missing``——不假装算过；
* **未知 op 原样交出去**：不在内部可解释集合里的 ``op`` 记 ``needs_backend``，
  而不是拒掉整包；
* 同一 ``(node, op, level, port, kind)`` 的多条事件合并成一条记录：状态按
  ``error > needs_backend > undetermined > missing > dropped > ok`` 取最坏，
  ``statuses`` 保留逐状态计数，``observations`` 记合并了多少条，``sample_count``
  相加（任一侧未知即保持未知）。

``finalize()`` 产出的顶层键与 Rust ``Observation`` 一致（``schema`` / ``events`` /
``provenance`` / ``meta``），额外带 ``state_version`` / ``n_records`` / ``counts`` /
``unmatched`` 四个审计键。
"""
from __future__ import annotations
from .. import data_tables

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Tuple
from ..contract.generated import schema_id

__all__ = data_tables.ref("protocol_tables", "aggregate.__all__", kind="list")

SCHEMA = schema_id("observation")

#: 状态合并优先级（数值越大越“坏”），与 PROTOCOL 的整包状态口径一致。
#: ``dropped`` 排在 ``ok`` 之上：被预算砍掉也必须看得见，但它不是 ``missing``。
STATUS_ORDER = data_tables.ref("protocol_tables", "aggregate.status_order", kind="dict")

#: 端口种类（Rust ``PortKind``）。旁路统计是 ``side``，事件是 ``event``。
PORT_KINDS = data_tables.ref("protocol_tables", "aggregate.port_kinds", kind="tuple")

#: 层级（Rust ``Level``）。
LEVELS = data_tables.ref("protocol_tables", "aggregate.levels", kind="tuple")

#: 内部能直接解释的 ``op``；其余一律 ``needs_backend``（开放式词表）。
#: 前半是模块级观测相位，后半是会话层生命周期事件（见 ``sessions``）。
KNOWN_OPS = frozenset({
    "observe", "transform", "pre", "forward", "backward", "loss",
    "gradient", "step", "token",
    "before_forward", "after_forward", "training_loss", "gradient_summary",
    "after_backward", "after_optimizer_step", "after_step",
})

#: 纯标记型事件：没有测量值，但“发生过”本身是有效状态（``ok``）、端口种类是
#: ``event``、``sample_count`` 缺省记 1（一次 forward / 一步 / 一个 token）。
MARKER_OPS = frozenset({"before_forward", "after_forward", "after_step",
                        "after_optimizer_step", "token"})

#: 事件里可直接当“测量值”的字段（按优先级）；没有 ``value`` 时从这里取。
MEASURE_KEYS = data_tables.ref("protocol_tables", "aggregate.measure_keys", kind="tuple")


@dataclass
class ObservationRecord:
    """一条可序列化观测记录（``atlas.observation/1`` 的 ``events`` 元素）。"""

    node: str
    op: str
    level: str
    port: str
    kind: str
    status: str
    value: Any = None
    unit: Optional[str] = None
    sample_count: Optional[int] = None
    window: Optional[Dict[str, Any]] = None
    state_version: Optional[int] = None
    freshness: Optional[str] = None
    cost: Optional[float] = None
    reason: Optional[str] = None
    provenance: Dict[str, Any] = field(default_factory=dict)
    meta: Dict[str, Any] = field(default_factory=dict)
    # —— 聚合审计字段（也在文档里，不属于“测量”本身）——
    observations: int = 0
    statuses: Dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """导出为 JSON 友好的字典；契约字段始终存在（缺失即 ``None``）。"""
        return {
            "node": self.node,
            "op": self.op,
            "level": self.level,
            "port": self.port,
            "kind": self.kind,
            "status": self.status,
            "value": self.value,
            "unit": self.unit,
            "sample_count": self.sample_count,
            "window": dict(self.window) if self.window is not None else None,
            "state_version": self.state_version,
            "freshness": self.freshness,
            "cost": self.cost,
            "reason": self.reason,
            "provenance": dict(self.provenance),
            "meta": dict(self.meta),
            "observations": int(self.observations),
            "statuses": dict(self.statuses),
        }


class Aggregator:
    """观测事件聚合器：``add(event)`` 累积，``finalize()`` 出文档。

    ``add`` 接受两类输入：

    * :class:`~atlas_runtime.nodes.contracts.ObservationEvent`（模块钩子产出）；
    * 普通 ``dict`` / 任何带 ``__dict__`` 的对象（``TrainingSession`` 的生命周期
      事件、外部执行器回传的记录），字段名按 :attr:`ALIASES` 读取。

    ``default_level`` 是事件里没写 ``level`` 时的兜底（默认 ``"l1"``：模块级
    观测是**原始测量**，不是推断出来的派生量）。``merge=False`` 时每条事件各自
    成一条记录，保留逐次观测的原始轨迹。
    """

    #: 事件字段别名（从左到右取第一个存在的）。端口 / 模式 / 状态也允许写在
    #: ``provenance`` 里（attachment 就是这么写的），读取时由 ``add`` 兜底。
    ALIASES: Dict[str, Tuple[str, ...]] = {
        "node": ("node", "node_id", "id"),
        "op": ("op", "phase", "event"),
        "level": ("level",),
        "port": ("port",),
        "kind": ("kind", "mode"),
        "status": ("status",),
        "unit": ("unit",),
        "sample_count": ("sample_count", "samples", "elements", "numel"),
        "window": ("window",),
        "freshness": ("freshness",),
        "cost": ("cost",),
        "reason": ("reason", "missing"),
        "provenance": ("provenance", "prov"),
        "value": ("value",),
        "stats": ("stats", "summary"),
        "dropped": ("dropped",),
    }

    def __init__(self, *, default_level: str = "l1", merge: bool = True) -> None:
        self.default_level = default_level
        self.merge = merge
        self.state_version = 0
        self._records: Dict[Tuple[Any, ...], ObservationRecord] = {}
        self._order: List[Tuple[Any, ...]] = []
        self.unmatched: List[Dict[str, Any]] = []
        self._nonce = 0

    # ------------------------------------------------------------------ 写入
    def add(self, event: Any) -> Optional[ObservationRecord]:
        """并入一条事件；返回被更新（或新建）的记录。

        完全没有 ``node`` 标识的事件不猜测归属，进 ``unmatched`` 留待审计。
        """
        raw = self._as_mapping(event)
        node = self._pick(raw, "node")
        if node is None or node == "":
            self.unmatched.append({"reason": "event has no node identity",
                                   "event": self._plain(raw)})
            return None
        node = str(node)
        op = _text(self._pick(raw, "op"), "observe")
        level = _level(self._pick(raw, "level"), self.default_level)

        prov = self._pick(raw, "provenance")
        prov = dict(prov) if isinstance(prov, Mapping) else {}
        # 端口 / 模式由 attachment 写进 provenance；顶层字段优先。
        port = _text(self._pick(raw, "port") or prov.get("port"), "output")

        raw_value = self._measurement(raw)
        stats = self._stats_of(raw)
        value = raw_value
        if isinstance(raw_value, Mapping):
            # ``value`` 本身是一份摘要：折成 stats，不当标量测量。
            if not stats:
                stats = dict(raw_value)
            value = None
        unserializable = _is_unserializable(value)
        status, reason = self._classify(op, raw, prov, stats, value)
        if unserializable:
            # 张量 / 自定义对象不能进 JSON：如实记 dropped，并给出可执行的修法。
            status = "dropped"
            reason = reason or "measurement value is not JSON-serializable; use stats_only"
            value = None
        kind = self._kind(raw, prov, op, value)
        unit = _text(self._pick(raw, "unit"), "") or None
        sample_count = self._sample_count(op, raw, stats, prov, value)
        window = self._window(raw, prov)
        cost = self._cost(raw, prov)
        freshness = _text(self._pick(raw, "freshness"), "") or None

        self.state_version += 1
        if self.merge:
            key: Tuple[Any, ...] = (node, op, level, port, kind)
        else:
            self._nonce += 1
            key = (node, op, level, port, kind, self._nonce)
        record = self._records.get(key)
        if record is None:
            record = ObservationRecord(
                node=node, op=op, level=level, port=port, kind=kind,
                status=status, value=_as_json_value(value), unit=unit,
                sample_count=sample_count, window=window,
                state_version=self.state_version, freshness=freshness,
                cost=cost, reason=reason, provenance=prov,
                observations=0, statuses={},
            )
            self._records[key] = record
            self._order.append(key)
        else:
            record.state_version = self.state_version
            record.status = _worse(record.status, status)
            if reason is not None:
                record.reason = reason
            record.sample_count = _add_count(record.sample_count, sample_count)
            if window is not None:
                record.window = window
            if unit is not None:
                record.unit = unit
            if freshness is not None:
                record.freshness = freshness
            if cost is not None:
                record.cost = cost
            merged_prov = dict(record.provenance)
            merged_prov.update(prov)
            record.provenance = merged_prov
            if value is not None:
                record.value = _as_json_value(value)
        record.observations += 1
        record.statuses[status] = record.statuses.setdefault(status, 0) + 1
        return record

    def extend(self, events: Iterable[Any]) -> None:
        """批量并入。"""
        for event in events:
            self.add(event)

    # ------------------------------------------------------------------ 输出
    def finalize(self, *, id: str = "", plan: str = "",
                 meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """产出 ``atlas.observation/1`` 文档（记录按首次出现顺序）。

        ``id`` / ``plan`` 原样写进顶层（Rust 侧要求非空且互相指回）；
        没给就留空串，由调用方补齐——这里不编造身份。
        """
        events = [self._records[key].to_dict() for key in self._order]
        counts: Dict[str, int] = {name: 0 for name in STATUS_ORDER}
        for record in events:
            counts[record["status"]] = counts.setdefault(record["status"], 0) + 1
        return {
            "schema": SCHEMA,
            "id": id,
            "plan": plan,
            "events": events,
            "provenance": {"state_version": self.state_version,
                           "n_records": len(events),
                           "counts": counts,
                           "evaluator": "atlas_runtime.nodes"},
            "meta": dict(meta or {}),
            # —— 以下三个是便于本地审计的冗余键（Rust 侧忽略未知键）——
            "state_version": self.state_version,
            "n_records": len(events),
            "counts": counts,
            "unmatched": list(self.unmatched),
        }

    def records(self) -> List[ObservationRecord]:
        """当前记录对象（可变视图，供测试 / 调试读取）。"""
        return [self._records[key] for key in self._order]

    def reset(self) -> None:
        """清空聚合状态（版本号归零）。"""
        self._records.clear()
        self._order.clear()
        self.unmatched.clear()
        self.state_version = 0
        self._nonce = 0

    # ------------------------------------------------------------------ 内部
    @staticmethod
    def _as_mapping(event: Any) -> Dict[str, Any]:
        if isinstance(event, Mapping):
            return dict(event)
        data = getattr(event, "__dict__", None)
        if isinstance(data, dict):
            return dict(data)
        # dataclass with slots 等：逐个别名用 getattr 读。
        return {name: getattr(event, name) for name in Aggregator.ALIASES
                if hasattr(event, name)}

    @staticmethod
    def _pick(raw: Mapping[str, Any], name: str) -> Any:
        for alias in Aggregator.ALIASES[name]:
            if alias in raw and raw[alias] is not None:
                return raw[alias]
        return None

    @staticmethod
    def _measurement(raw: Mapping[str, Any]) -> Any:
        """取一条事件里的“测量值”（可能是映射、数值、张量或字符串）。"""
        for name in MEASURE_KEYS:
            if name not in raw or raw[name] is None:
                continue
            candidate = raw[name]
            if isinstance(candidate, bool):
                continue
            return candidate
        return None

    @staticmethod
    def _stats_of(raw: Mapping[str, Any]) -> Dict[str, Any]:
        for container in ("stats", "summary"):
            candidate = raw.get(container)
            if isinstance(candidate, Mapping):
                return dict(candidate)
        return {}

    @staticmethod
    def _plain(raw: Mapping[str, Any]) -> Dict[str, Any]:
        """把无法归类的事件压成可序列化摘要（审计用）。"""
        out: Dict[str, Any] = {}
        for key, value in raw.items():
            if isinstance(value, (str, int, float, bool)) or value is None:
                out[key] = value
            else:
                out[key] = type(value).__name__
        return out

    def _classify(self, op: str, raw: Mapping[str, Any], prov: Mapping[str, Any],
                  stats: Mapping[str, Any], value: Any) -> Tuple[str, Optional[str]]:
        """决定状态与原因；未知状态一律 ``needs_backend``，不折叠成 ok。

        ``status`` 可以写在事件顶层，也可以写在 ``provenance['status']``
        （attachment 用它把“该端口此相位没有值”记成 ``missing``）。
        """
        explicit = self._pick(raw, "status")
        if explicit is None:
            explicit = prov.get("status")
        reason = self._pick(raw, "reason")
        reason = str(reason) if reason not in (None, "") else None
        known = op in KNOWN_OPS

        if explicit is not None:
            status = _text(explicit, "")
            if status not in STATUS_ORDER:
                return "needs_backend", ("unrecognized status %r" % status)
            if status == "ok":
                if not known:
                    # 声称 ok 的 op 内部并不认识：不假装算过，交给外部执行器。
                    return "needs_backend", reason or ("op %r is not evaluated internally" % op)
                if op not in MARKER_OPS and not self._has_measurement(stats, value):
                    # 声称 ok 却没有测量值：不信任，记 missing。
                    return "missing", reason or "status ok but no measurement payload"
            return status, reason
        if not known:
            return "needs_backend", ("op %r is not evaluated internally" % op)
        if bool(self._pick(raw, "dropped")):
            return "dropped", reason or "capture dropped by policy"
        if op in MARKER_OPS:
            return "ok", reason
        if not self._has_measurement(stats, value):
            return "missing", reason or "no measurement payload"
        return "ok", reason

    @staticmethod
    def _has_measurement(stats: Mapping[str, Any], value: Any) -> bool:
        """载荷里到底有没有“量”：没有就是 missing，绝不拿 0 顶上。"""
        if value is not None:
            return True
        if not stats:
            return False
        # stats_only 的摘要里 mean=None 表示空张量 ⇒ 没有可用测量。
        if "mean" in stats:
            return stats.get("mean") is not None
        if "value" in stats:
            return stats.get("value") is not None
        # numel 未声明 ⇒ 不假定为 1；只有**显式声明**且为 0 才判空（PY-6）。
        declared_numel = stats.get("numel")
        if declared_numel is not None and not declared_numel:
            return False
        return any(key in stats for key in ("mean", "std", "sum", "norm", "rms", "value"))

    def _kind(self, raw: Mapping[str, Any], prov: Mapping[str, Any], op: str,
              value: Any) -> str:
        """端口种类（Rust ``PortKind`` 词表）。

        * 事件显式给了合法 ``kind``（``primary`` / ``side`` / ``event`` /
          ``artifact``）就照抄；
        * 标记事件（token / before_forward / after_step…）⇒ ``event``；
        * 没有标量值（``stats_only`` 摘要、被丢弃的记录）⇒ ``side``；
        * 其余带值的观测 ⇒ ``primary``。
        """
        explicit = _text(self._pick(raw, "kind"), "")
        if explicit in PORT_KINDS:
            return explicit
        mode = _text(prov.get("mode"), "")
        if op in MARKER_OPS or mode == "event":
            return "event"
        if value is None:
            return "side"
        return "primary"

    def _sample_count(self, op: str, raw: Mapping[str, Any], stats: Mapping[str, Any],
                      prov: Mapping[str, Any], value: Any) -> Optional[int]:
        """样本数：显式字段优先；标记事件与单标量缺省为 1；未知就是 ``None``。"""
        for source in (raw, stats, prov):
            for name in ("sample_count", "samples", "elements", "numel", "n"):
                got = source.get(name) if isinstance(source, Mapping) else None
                if isinstance(got, int) and not isinstance(got, bool):
                    return int(got)
        numel = getattr(value, "numel", None)  # 张量值：用元素数，而不是 1
        if callable(numel):
            try:
                return int(numel())
            except (TypeError, RuntimeError):
                pass
        if op in MARKER_OPS or value is not None:
            return 1
        if stats.get("mean") is not None and "numel" not in stats:
            return 1  # 标量摘要本身就是一个样本
        return None

    def _window(self, raw: Mapping[str, Any],
                prov: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
        """窗口：``{size, begin, end}``；起止是**事件序号**，不是样本下标。"""
        window = self._pick(raw, "window")
        if isinstance(window, Mapping):
            return dict(window)
        if isinstance(window, int) and not isinstance(window, bool):
            return {"size": int(window)}
        size = prov.get("window")
        begin = prov.get("window_begin")
        end = prov.get("window_end")
        if size is None and begin is None and end is None:
            return None
        if end is None:
            end = begin  # 单次观测：起止都落在同一个事件序号上
        return {"size": size, "begin": begin, "end": end}

    def _cost(self, raw: Mapping[str, Any], prov: Mapping[str, Any]) -> Optional[float]:
        """成本：事件顶层或 provenance 里的 ``cost``；映射取 ``forward`` 计数字段。"""
        for source in (raw, prov):
            candidate = source.get("cost") if isinstance(source, Mapping) else None
            if isinstance(candidate, bool):
                continue
            if isinstance(candidate, (int, float)):
                return float(candidate)
            if isinstance(candidate, Mapping):
                for name in ("forward", "total", "value", "cost"):
                    got = candidate.get(name)
                    if isinstance(got, (int, float)) and not isinstance(got, bool):
                        return float(got)
        return None


def _worse(left: str, right: str) -> str:
    """按 ``STATUS_ORDER`` 返回更坏（最需被看见）的状态。"""
    if STATUS_ORDER.get(right, -1) > STATUS_ORDER.get(left, -1):
        return right
    return left


def _as_json_value(value: Any) -> Any:
    """把测量值折成 JSON 可序列化的形式；张量 / 自定义对象返回 ``None``。"""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value) if isinstance(value, float) else int(value)
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping):
        return {str(k): _as_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_as_json_value(v) for v in value]
    return None


def _is_unserializable(value: Any) -> bool:
    """判断测量值是否无法写进 JSON（张量、自定义对象等）。"""
    if value is None or isinstance(value, (Mapping, str, int, float)):
        return False
    return True


def _text(value: Any, default: str) -> str:
    """把字段值折成文本：``Enum`` 取 ``.value``（``Phase.FORWARD`` → ``"forward"``）。"""
    if value is None or value == "":
        return default
    enum_value = getattr(value, "value", None)
    if isinstance(enum_value, str):
        return enum_value
    return str(value)


def _level(value: Any, default: str) -> str:
    """层级规范化：``L1`` / ``1`` / ``l1`` 都归成 Rust 的 ``l1``；未知名原样保留。

    层级是开放词表（``l1`` / ``l2`` / ``l3`` / ``unknown``），但大小写不统一会让
    ``l1`` 与 ``L1`` 变成两条记录，所以这里只做大小写与常见别名的归一。
    """
    text = _text(value, default).strip()
    lowered = text.lower()
    if lowered in LEVELS:
        return lowered
    # ``1`` / ``l0``（老产物把模块级观测写成 L0）都归到 ``l1``：原始测量。
    if lowered in ("1", "l0"):
        return "l1"
    return text or default


def _add_count(left: Optional[int], right: Optional[int]) -> Optional[int]:
    """计数相加；任一侧未知就保持未知（不把 None 当 0）。"""
    if right is None:
        return left
    if left is None:
        return right
    return int(left) + int(right)


def aggregate_events(events: Iterable[Any], **kwargs) -> Dict[str, Any]:
    """一次性聚合：等价于 ``Aggregator(**kwargs)`` + ``extend`` + ``finalize``。"""
    aggregator = Aggregator(**kwargs)
    aggregator.extend(events)
    return aggregator.finalize()
