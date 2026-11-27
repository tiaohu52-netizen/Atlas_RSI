"""atlas_runtime.probes.base -- **角色化探针基座**

探针的定义：**按角色挂在模型上**，不按名字、不按架构。
  · 声明层给"谁扮演哪个角色" ⇒ 探针只认角色
  ⇒ 换模型（MoE / 别的家族）时，探针与判据一行不改

三个基类：
  Probe      : 探针协议（collect → List[Bundle]）
  Batch      : 输入批次契约（token / 目标 / 段轴）——**与架构无关**
  RoleHooks  : 按角色挂 forward / pre hook 的小工具
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence


from ..contract import Axis, Bundle, Caliber, Provenance


def with_value_dtype(caliber: Caliber, value: Any) -> Caliber:
    """返回一条**只改了 ``source_dtype``** 的口径：写这条读数的真实 dtype。

    为什么按读数而不是按探针族共用一个：同一个探针族里既有 float32 的激活，也有
    int64 的位置 / 标签 / 计数，还有带 NaN 的 float64 拼装数组。口径里的 dtype 是
    **可比性身份**（PY-9）：写错的 dtype 会让下游把不可比的读数相减。
    """
    import numpy as np
    extra: Dict[str, Any] = dict(caliber.extra or {})
    extra["source_dtype"] = str(np.asarray(value).dtype)
    return dataclasses.replace(caliber, extra=extra)


@dataclass
class Batch:
    """一批待分析的输入。**所有探针的输入契约**（与模型架构无关）。

    input_ids : [1,T] 或 [B,T]  完整上下文 token
    target_ids: [B,T]  逐位置目标 token（teacher-forced 的下一个 token；无效位为 -100）
    seg_ids   : [B,T]  每个位置属于哪一段（段轴；-1 = 无）
    seg_names : 段名（顺序 = seg id）
    positions : [B,T]  被评测的位置（正文等）；无效位 False
    sample_id : 行 id
    """
    sample_id: str
    input_ids: torch.Tensor
    target_ids: torch.Tensor
    seg_ids: Optional[torch.Tensor] = None
    seg_names: List[str] = field(default_factory=list)
    positions: Optional[torch.Tensor] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    @property
    def B(self) -> int:
        return int(self.input_ids.shape[0])

    @property
    def T(self) -> int:
        return int(self.input_ids.shape[1])

    def mask(self, device=None) -> torch.Tensor:
        """被评测位置的有效掩码 [B,T]"""
        import torch
        if self.positions is None:
            return torch.ones_like(self.target_ids, dtype=torch.bool)
        return self.positions.bool()

    def valid_targets(self, device=None) -> torch.Tensor:
        t = self.target_ids
        return (t >= 0) & self.mask(device)


class Probe:
    """探针协议。

    key          : 探针 id（bundle key 前缀）
    needs_roles  : 需要哪些角色存在（缺失则该探针在该模型上不可用，**不报错**）
    collect(ctx) : 收集 → List[Bundle]
    """
    key: str = "probe"
    needs_roles: Sequence[str] = ()
    unit: str = "scalar"

    def available(self, manifest: Dict[str, Any]) -> bool:
        roles = manifest.get("roles", {})
        return all(r in roles for r in self.needs_roles)

    def collect(self, ctx: "ProbeContext") -> List[Bundle]:
        raise NotImplementedError

    # 便捷构造 bundle（自动带上口径与溯源）
    def make(self, ctx: "ProbeContext", suffix: str, value, *, kind="scalar", axes=None,
             unit=None, caliber=None, meta=None) -> Bundle:
        key = "%s.%s" % (self.key, suffix) if suffix else self.key
        b = Bundle(key=key, value=value, kind=kind, axes=axes or {},
                   caliber=caliber or ctx.caliber(), provenance=ctx.provenance(),
                   unit=unit or self.unit, meta=meta or {})
        return b


class ProbeContext:
    """探针运行上下文：模型 + 声明 + 批次 + 共享缓存 + 口径/溯源。"""

    def __init__(self, model: nn.Module, manifest: Dict[str, Any], batch: Batch,
                 device: str = "cpu", snapshot_id: str = "", caliber: Optional[Caliber] = None,
                 script: str = "", model_hash: str = ""):
        self.model = model
        self.manifest = manifest
        self.batch = batch
        self.device = device
        self.snapshot_id = snapshot_id
        self._caliber = caliber or Caliber(estimator="atlas_runtime.probe", rowset="?",
                                           n=batch.B, aggregation="mean_over_positions",
                                           scope="n/a")
        self._prov = Provenance(artifact="", script=script, model_hash=model_hash or manifest.get("weight_hash", ""),
                                snapshot_id=snapshot_id)
        self.cache: Dict[str, Any] = {}

    def caliber(self) -> Caliber:
        return self._caliber

    def set_caliber(self, c: Caliber) -> None:
        self._caliber = c

    def provenance(self) -> Provenance:
        return self._prov

    def roles(self) -> Dict[str, List[str]]:
        return self.manifest.get("roles", {})

    def modules_of(self, role: str) -> List[nn.Module]:
        mods = dict(self.model.named_modules())
        out = []
        for n in self.roles().get(role, []):
            if n in mods:
                out.append(mods[n])
        return out

    def module_names_of(self, role: str) -> List[str]:
        return list(self.roles().get(role, []))


class RoleHooks:
    """按角色挂 hook 的小工具（自动清理，统一兼容 PyTorch 模块与 Atlas 虚构模型）。"""

    def __init__(self, model: Any):
        self.model = model
        self.handles: List[Any] = []
        self._mods = dict(model.named_modules()) if hasattr(model, "named_modules") else {}
        self._bus = None
        self._bus_detach = None

    def _ensure_bus(self):
        if self._bus is None:
            from ..hooks import HookBus
            self._bus = HookBus()
            self._bus_detach = self.model.attach_hook_bus(self._bus)
        return self._bus

    def forward(self, role: str, fn: Callable, only: Optional[Sequence[str]] = None) -> int:
        if hasattr(self.model, "attach_hook_bus"):
            bus = self._ensure_bus()
            roles = self.model.atlas_roles() if hasattr(self.model, "atlas_roles") else {}
            targets = list(roles.get(role, ()))
            if only is not None:
                targets = [t for t in targets if t in only]
            for t in targets:
                self.handles.append(bus.register("post_forward", lambda ctx, _fn=fn: _fn(ctx.target, ctx.args, ctx.output), target=t, role=role))
            return len(targets)
        n = 0
        for name, m in self._mods.items():
            if role not in name:      # 占位：真实实现用 manifest 过滤，见 attach_by_role
                continue
            if only is not None and name not in only:
                continue
            self.handles.append(m.register_forward_hook(fn))
            n += 1
        return n

    def forward_by_role(self, role: str, fn: Callable,
                        names: Optional[Sequence[str]] = None) -> int:
        """按 manifest 的角色表挂 hook（names = 该角色的模块名列表）。"""
        if hasattr(self.model, "attach_hook_bus"):
            bus = self._ensure_bus()
            targets = list(names or [])
            for nm in targets:
                self.handles.append(bus.register("post_forward", lambda ctx, _fn=fn: _fn(ctx.target, ctx.args, ctx.output), target=nm, role=role))
            return len(targets)
        n = 0
        for nm in (names or []):
            m = self._mods.get(nm)
            if m is None:
                continue
            self.handles.append(m.register_forward_hook(fn))
            n += 1
        return n

    def pre_by_role(self, role: str, fn: Callable,
                    names: Optional[Sequence[str]] = None) -> int:
        if hasattr(self.model, "attach_hook_bus"):
            bus = self._ensure_bus()
            targets = list(names or [])
            for nm in targets:
                self.handles.append(bus.register("pre_forward", lambda ctx, _fn=fn: _fn(ctx.target, ctx.args), target=nm, role=role))
            return len(targets)
        n = 0
        for nm in (names or []):
            m = self._mods.get(nm)
            if m is None:
                continue
            self.handles.append(m.register_forward_pre_hook(fn))
            n += 1
        return n

    def remove(self) -> None:
        for h in self.handles:
            try:
                h.remove()
            except Exception:
                pass
        self.handles = []
        if self._bus_detach is not None:
            try:
                self._bus_detach()
            finally:
                self._bus_detach = None
                self._bus = None


class ProbeRegistry:
    """探针注册表（按 key 索引）。"""

    def __init__(self):
        self.probes: Dict[str, Probe] = {}

    def register(self, p: Probe) -> Probe:
        self.probes[p.key] = p
        return p

    def get(self, key: str) -> Probe:
        if key not in self.probes:
            raise KeyError("未注册的探针: %r（已注册: %s）" % (key, ", ".join(self.probes)))
        return self.probes[key]

    def run(self, ctx: ProbeContext, only: Optional[Sequence[str]] = None) -> List[Bundle]:
        out: List[Bundle] = []
        keys = list(only) if only else list(self.probes)
        for k in keys:
            p = self.probes[k]
            if not p.available(ctx.manifest):
                continue
            try:
                out.extend(p.collect(ctx))
            except Exception as e:
                raise RuntimeError("探针 %r 失败: %s: %s" % (k, type(e).__name__, e))
        return out
