# -*- coding: utf-8 -*-
"""把节点计划（:mod:`atlas_runtime.nodes.plan`）落到已有模型上。

语义约束（全部在测试里逐条证明）：

* **零扰动**：``observe`` 节点只读不写，前向输出与参数位级不变；
* **变换节点**：``transform`` 可以改输出，但绝不改参数；它与同模块的 observe
  节点可以共存，钩子注册顺序固定为：先全部 observe，再按声明顺序注册 transform
  （见 ``order_key``），所以 observe 看到的是**变换前**的值；
* **fail-closed**：先整体解析、整体挂载，任何一步失败就撤掉本次挂的钩子并抛错，
  不存在“部分附着”的中间态；
* **可重入**：``attach`` 幂等、``detach`` 后可以再次 ``attach``；
* **事件必带 ``window``**：让 :class:`StreamingObserver` 能按节点切窗口。
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple


from .contracts import (CapturePolicy, NodeSpec, ObservationEvent, ObservationMode, Phase,
                        normalize_port)
from .hooks import HookSession
from .resolver import NodeResolver, TreeIndex, parse_selector
from .store import CaptureStore

__all__ = ["AtlasAttachment"]


def order_key(spec: NodeSpec) -> Tuple[int, int]:
    """同一模块上钩子的确定性顺序。

    ``phase``（pre 在 forward 前）→ ``mode``（observe 先于 transform）。
    同相位同模式时由调用方追加**声明序号**决胜，所以“声明顺序”只在组内生效：
    跨模式时 observe 恒先于 transform（observe 看到的是变换前的值）。
    """
    phase_rank = 0 if spec.phase == Phase.PRE else 1
    mode_rank = 0 if spec.mode == ObservationMode.OBSERVE else 1
    return (phase_rank, mode_rank)


class AtlasAttachment:
    """把节点挂到已加载模型上；默认回调返回 ``None``（只观测不改输出）。

    ``plan`` 是展开后的挂载计划（``(spec, order, module_path, module)``），
    顺序就是实际注册钩子的顺序，测试与 ``flush()`` 都会核对它。
    """

    def __init__(self, model: nn.Module, manifest: Optional[Dict[str, Any]] = None,
                 specs: Optional[Iterable[NodeSpec]] = None, *, max_bytes: int = 64 * 1024 * 1024,
                 callback: Optional[Callable[[ObservationEvent], None]] = None):
        self.model = model
        self.manifest = manifest or {}
        self.specs = list(specs or [])
        self.index = TreeIndex(model, self.manifest)
        self.resolver = NodeResolver(model, self.manifest, index=self.index)
        self.store = CaptureStore(max_bytes=max_bytes)
        self.callback = callback
        self.session: Optional[HookSession] = None
        self.paused = False
        self.sequence = 0
        self._node_counts: Dict[str, int] = {}
        self.plan: List[Tuple[NodeSpec, int, str, nn.Module]] = []

    # ================================================================ 生命周期
    def attach(self) -> "AtlasAttachment":
        """整体解析 + 整体挂载；任何失败都回滚（fail-closed）。"""
        if self.session is not None:
            return self  # 幂等
        plan, session = self._build_plan()
        try:
            for spec, _order, _path, module in plan:
                self._register(session, spec, module)
        except Exception:
            session.remove()
            raise
        session.attached = True
        self.session = session
        self.plan = plan
        return self

    def detach(self) -> None:
        """移除全部钩子（可重入：重复调用无副作用）。"""
        if self.session is not None:
            self.session.remove()
            self.session = None
        self.plan = []

    def __enter__(self) -> "AtlasAttachment":
        """``with`` 用法：进入时附着。"""
        return self.attach()

    def __exit__(self, exc_type, exc, tb):
        """``with`` 退出时一定移除钩子——包括前向里抛异常的情况。"""
        self.detach()
        return False

    def close(self) -> None:
        self.detach()
        self.store.clear()

    def pause(self) -> None:
        """挂起：钩子仍在，但不再产出事件、也不再改输出。"""
        self.paused = True

    def resume(self) -> None:
        self.paused = False

    def flush(self) -> Dict[str, Any]:
        """当前进度：事件序号、存储字节、逐节点计数与挂载计划。"""
        return {"sequence": self.sequence, "bytes": self.store.bytes_used,
                "counts": dict(self._node_counts),
                "hooks": self.hook_count,
                "plan": [(spec.id, path, spec.port, spec.mode.value)
                         for spec, _o, path, _m in self.plan]}

    @property
    def hook_count(self) -> int:
        return len(self.session.handles) if self.session is not None else 0

    # ================================================================ 解析
    def _build_plan(self) -> Tuple[List[Tuple[NodeSpec, int, str, nn.Module]], HookSession]:
        """整体解析：任何节点解析失败都直接抛错（此时还没挂任何钩子）。"""
        rows: List[Tuple[NodeSpec, int, str, nn.Module]] = []
        for spec in self.specs:
            self._validate_spec(spec)
            paths = self.resolver.resolve_paths(spec)
            if not paths:
                raise ValueError("node %s target resolved to no modules: %s"
                                 % (spec.id, spec.target))
            for path in paths:
                rows.append((spec, len(rows), path, self.index.modules[path]))
        rows.sort(key=self._sort_key)
        return rows, HookSession()

    @staticmethod
    def _validate_spec(spec: NodeSpec) -> None:
        if spec.mode == ObservationMode.TRANSFORM and spec.transform is None:
            raise ValueError("transform node %s has no transform function" % spec.id)
        if spec.phase not in (Phase.PRE, Phase.FORWARD):
            raise ValueError("phase %s requires a training/generation session" % spec.phase.value)
        normalize_port(spec.port)  # 端口写错在这里就停（不进挂载阶段）
        selector = spec.selector if spec.selector is not None else (spec.metadata or {}).get("selector")
        if selector is not None:
            parse_selector(selector)  # selector 写错同样 fail-closed（升到 ValueError）

    @staticmethod
    def _sort_key(row: Tuple[NodeSpec, int, str, nn.Module]):
        spec, order, _path, _module = row
        return order_key(spec) + (order, spec.id)

    def _register(self, session: HookSession, spec: NodeSpec, module: nn.Module) -> None:
        """按端口/相位/模式选钩子类型并注册；失败由 attach 统一回滚。"""
        port = normalize_port(spec.port)
        if spec.phase == Phase.PRE:
            if spec.mode == ObservationMode.TRANSFORM:
                session.pre(module, self._transform_pre(spec))
            else:
                session.pre(module, self._pre_callback(spec, port))
            return
        if spec.mode == ObservationMode.TRANSFORM:
            session.forward(module, self._transform_forward(spec))
        else:
            session.forward(module, self._forward_callback(spec, port))

    # ================================================================ 钩子
    def _pre_callback(self, spec: NodeSpec, port: str):
        """``pre`` 阶段的只读钩子：``port='input'`` 看模块入参，``output`` 记 missing。"""
        def callback(module, args):
            if self.paused:
                return None
            if port == "input":
                self._emit(spec, args[0] if args else None)
            else:  # observe + pre + output：模块还没算完，输出根本不存在
                self._emit_missing(spec, "pre-phase has no output; use port='input'")
            return None
        return callback

    def _forward_callback(self, spec: NodeSpec, port: str):
        """``forward`` 阶段的只读钩子：恒返回 ``None``，绝不改输出。"""
        def callback(module, args, output):
            if self.paused:
                return None
            if port == "input":
                self._emit(spec, args[0] if args else None)
            else:
                self._emit(spec, self._first_tensor(output))
            return None
        return callback

    def _transform_pre(self, spec: NodeSpec):
        """``pre`` 阶段的变换钩子：改写模块入参（返回元组），只改数据不改权重。"""
        import torch
        def callback(module, args):
            if self.paused:
                return None
            updated = spec.transform(module, args, None)
            if isinstance(updated, torch.Tensor):
                self._emit(spec, updated)
            if updated is None:
                return None
            return updated if isinstance(updated, tuple) else (updated,)
        return callback

    def _transform_forward(self, spec: NodeSpec):
        """``forward`` 阶段的变换钩子：返回值替换模块输出。"""
        import torch
        def callback(module, args, output):
            if self.paused:
                return None
            value = spec.transform(module, args, output)
            if isinstance(value, torch.Tensor):
                self._emit(spec, value)
            return value
        return callback

    @staticmethod
    def _first_tensor(value: Any) -> Any:
        """模块输出可能是 tuple/list：观测取第一个元素（与旧行为一致）。"""
        if isinstance(value, (tuple, list)):
            return value[0] if value else None
        return value

    # ================================================================ 事件
    def _emit(self, spec: NodeSpec, value: Any) -> None:
        """every / window 跳过 + 捕获 + 回调。"""
        index = self._node_counts.setdefault(spec.id, 0)
        self._node_counts[spec.id] = index + 1
        if index % spec.every:
            return
        self._record(spec, value, index)

    def _emit_missing(self, spec: NodeSpec, reason: str) -> None:
        """解析得到模块，但该端口在此相位没有值：如实记 ``missing``，不补 0。

        事件里用 ``provenance['status'] = "missing"`` 明确表达；``dropped`` 保持
        ``False``——这不是“被淘汰”，是“这个相位根本没有这个值”。
        """
        index = self._node_counts.setdefault(spec.id, 0)
        self._node_counts[spec.id] = index + 1
        if index % spec.every or self.callback is None:
            return
        self.sequence += 1
        self.callback(self._make_event(spec, index, value=None, stats={},
                                       reason=reason, status="missing"))

    def _record(self, spec: NodeSpec, value: Any, index: int) -> None:
        self.sequence += 1
        captured = self.store.put(spec.id, value, spec.capture)
        is_stats = spec.capture == CapturePolicy.STATS_ONLY
        dropped = captured.value is None and captured.reason in ("oversized", "dropped")
        reason = captured.reason if dropped else None
        if dropped:
            stats: Dict[str, Any] = {}
        elif is_stats:
            stats = self._as_stats(captured.value)
        else:
            stats = {}
        event = self._make_event(
            spec, index,
            value=captured.value if (not is_stats and not dropped) else None,
            stats=stats,
            dropped=dropped, reason=reason,
            status="dropped" if dropped else None,
            extra={"dropped_keys": captured.dropped} if captured.dropped else None,
        )
        if spec.capture != CapturePolicy.RETAIN_GRAPH:
            self.store.pop(spec.id)
        if self.callback is not None:
            self.callback(event)

    @staticmethod
    def _as_stats(value: Any) -> Dict[str, Any]:
        """事件里的 ``stats`` 必须是可序列化字典；非张量/非字典的观测包一层。"""
        if isinstance(value, dict):
            return value
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return {"value": float(value), "numel": 1, "mean": float(value)}
        return {"value": None, "kind": type(value).__name__}

    def _make_event(self, spec: NodeSpec, index: int, *, value: Any, stats: Dict[str, Any],
                    dropped: bool = False, reason: Optional[str] = None,
                    status: Optional[str] = None,
                    extra: Optional[Dict[str, Any]] = None) -> ObservationEvent:
        provenance: Dict[str, Any] = {
            "target": spec.target, "target_kind": spec.target_kind,
            "port": normalize_port(spec.port), "mode": spec.mode.value,
            "window": spec.window, "every": spec.every,
            "window_begin": index, "window_end": index,
        }
        if status is not None:
            provenance["status"] = status
        if extra:
            provenance.update(extra)
        return ObservationEvent(
            node_id=spec.id, phase=spec.phase, sequence=self.sequence,
            value=value, stats=stats, provenance=provenance,
            dropped=dropped, reason=reason, status=status,
        )
