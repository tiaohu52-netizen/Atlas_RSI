"""Unified Atlas Hook Bus for PyTorch modules, fictional specimens, and runtime lifecycles.

Provides a single composable hook substrate across:
- Model execution (`pre_forward`, `post_forward`, `pre_step`, `post_step`)
- Diagnostic probes & weight interventions (`on_probe`, `on_edit`)
- Error observation (`on_error`)

Works identically on PyTorch ``nn.Module`` trees and Atlas native/fictional models
that expose ``attach_hook_bus(bus)`` (such as ``MicroTransformerSpecimen``,
``SpecimenModel``, ``BlackBoxModel``, and ``StatefulModel``).
"""
from __future__ import annotations

from collections import defaultdict
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

HOOK_POINTS = (
    "pre_forward",
    "post_forward",
    "pre_step",
    "post_step",
    "on_edit",
    "on_probe",
    "on_error",
)


@dataclass
class HookContext:
    """Mutable payload passed through matching callbacks on a single hook emission."""

    point: str
    target: str = "*"
    role: Optional[str] = None
    args: Tuple[Any, ...] = ()
    kwargs: Dict[str, Any] = field(default_factory=dict)
    output: Any = None
    state: Dict[str, Any] = field(default_factory=dict)
    meta: Dict[str, Any] = field(default_factory=dict)
    modified: bool = False


class HookHandle:
    """Handle for a single registered hook; supports idempotent ``remove()`` and ``with`` blocks."""

    def __init__(
        self,
        bus: "HookBus",
        handle_id: str,
        point: str,
        target: str,
        role: Optional[str],
        priority: int,
        seq: int,
        callback: Callable[[HookContext], Any],
        name: Optional[str] = None,
    ) -> None:
        self._bus = bus
        self.id = handle_id
        self.point = point
        self.target = target
        self.role = role
        self.priority = priority
        self.seq = seq
        self.callback = callback
        self.name = name or getattr(callback, "__name__", handle_id)
        self.hit_count = 0
        self.active = True

    def remove(self) -> None:
        if self.active:
            self.active = False
            self._bus._detach(self)

    def __enter__(self) -> "HookHandle":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.remove()


class HookBus:
    """Deterministic, priority-ordered hook bus with scoped automatic cleanup."""

    def __init__(self) -> None:
        self._handles: Dict[str, List[HookHandle]] = defaultdict(list)
        self._seq = 0

    def register(
        self,
        point: str,
        callback: Callable[[HookContext], Any],
        *,
        target: str = "*",
        role: Optional[str] = None,
        priority: int = 0,
        name: Optional[str] = None,
    ) -> HookHandle:
        if point not in HOOK_POINTS:
            raise ValueError(f"unknown hook point {point!r}; expected one of {HOOK_POINTS}")
        if not callable(callback):
            raise TypeError("hook callback must be callable")
        self._seq += 1
        hid = f"hook-{self._seq}"
        handle = HookHandle(
            bus=self,
            handle_id=hid,
            point=point,
            target=str(target or "*"),
            role=role,
            priority=int(priority),
            seq=self._seq,
            callback=callback,
            name=name,
        )
        bucket = self._handles[point]
        bucket.append(handle)
        bucket.sort(key=lambda h: (h.priority, h.seq))
        return handle

    def _detach(self, handle: HookHandle) -> None:
        bucket = self._handles.get(handle.point)
        if bucket:
            self._handles[handle.point] = [h for h in bucket if h.id != handle.id]

    def has_hooks(self, point: Optional[str] = None) -> bool:
        if point is not None:
            return any(h.active for h in self._handles.get(point, ()))
        return any(h.active for bucket in self._handles.values() for h in bucket)

    def targets_for(self, point: str) -> List[str]:
        return [h.target for h in self._handles.get(point, ()) if h.active]

    def roles_for(self, point: str) -> List[str]:
        return [h.role for h in self._handles.get(point, ()) if h.active and h.role is not None]

    def _matches(self, handle: HookHandle, target: str, role: Optional[str]) -> bool:
        if not handle.active:
            return False
        if handle.role is not None and role != handle.role:
            return False
        if handle.target == "*" or handle.target == target:
            return True
        if handle.target.endswith("*"):
            return target.startswith(handle.target[:-1])
        return False

    def emit(
        self,
        point: str,
        target: str = "*",
        *,
        role: Optional[str] = None,
        args: Tuple[Any, ...] = (),
        kwargs: Optional[Dict[str, Any]] = None,
        output: Any = None,
        state: Optional[Dict[str, Any]] = None,
        meta: Optional[Dict[str, Any]] = None,
    ) -> HookContext:
        if point not in HOOK_POINTS:
            raise ValueError(f"unknown hook point {point!r}")
        ctx = HookContext(
            point=point,
            target=target,
            role=role,
            args=tuple(args),
            kwargs=dict(kwargs or {}),
            output=output,
            state=dict(state or {}),
            meta=dict(meta or {}),
        )
        for handle in list(self._handles.get(point, ())):
            if not self._matches(handle, target, role):
                continue
            handle.hit_count += 1
            try:
                result = handle.callback(ctx)
            except BaseException as exc:
                if point != "on_error":
                    self.emit(
                        "on_error",
                        target=target,
                        role=role,
                        state={"origin_point": point, "handle_id": handle.id},
                        meta={"error_type": type(exc).__name__, "error": str(exc)},
                    )
                raise
            if result is not None:
                ctx.modified = True
                if point == "pre_forward":
                    if isinstance(result, tuple):
                        ctx.args = result
                    else:
                        ctx.args = (result,)
                elif point == "post_forward":
                    ctx.output = result
                elif isinstance(result, dict):
                    ctx.state.update(result)
        return ctx

    @contextmanager
    def scoped(self):
        """Yield a temporary scoped registrar that removes all hooks added within the block."""
        created: List[HookHandle] = []

        class _Scope:
            def register(
                self_scope,
                point: str,
                callback: Callable[[HookContext], Any],
                *,
                target: str = "*",
                role: Optional[str] = None,
                priority: int = 0,
                name: Optional[str] = None,
            ) -> HookHandle:
                h = self.register(point, callback, target=target, role=role, priority=priority, name=name)
                created.append(h)
                return h

        try:
            yield _Scope()
        finally:
            for h in reversed(created):
                h.remove()

    def clear(self) -> None:
        for bucket in self._handles.values():
            for h in bucket:
                h.active = False
        self._handles.clear()

    def stats(self) -> Dict[str, Any]:
        all_handles = [h for bucket in self._handles.values() for h in bucket if h.active]
        by_point = {
            pt: sum(h.hit_count for h in self._handles.get(pt, ()) if h.active)
            for pt in HOOK_POINTS
            if self._handles.get(pt)
        }
        return {
            "registered": len(all_handles),
            "total_hits": sum(h.hit_count for h in all_handles),
            "by_point": by_point,
            "handles": [
                {
                    "id": h.id,
                    "name": h.name,
                    "point": h.point,
                    "target": h.target,
                    "role": h.role,
                    "hits": h.hit_count,
                }
                for h in all_handles
            ],
        }


def _inverse_roles(manifest: Optional[Mapping[str, Any]]) -> Dict[str, str]:
    roles = (manifest or {}).get("roles") or {}
    out: Dict[str, str] = {}
    if isinstance(roles, Mapping):
        for role_name, mod_names in roles.items():
            if isinstance(mod_names, (list, tuple)):
                for mod in mod_names:
                    out.setdefault(str(mod), str(role_name))
    return out


def attach_model_hooks(
    model: Any,
    bus: HookBus,
    manifest: Optional[Mapping[str, Any]] = None,
) -> ExitStack:
    """Attach a ``HookBus`` cleanly to either an Atlas specimen or a PyTorch ``nn.Module``."""
    stack = ExitStack()
    if hasattr(model, "attach_hook_bus") and callable(model.attach_hook_bus):
        detach = model.attach_hook_bus(bus)
        if callable(detach):
            stack.callback(detach)
        return stack

    named = getattr(model, "named_modules", None)
    if not callable(named):
        return stack

    role_of = _inverse_roles(manifest)
    need_pre = bus.has_hooks("pre_forward")
    need_post = bus.has_hooks("post_forward")
    if not need_pre and not need_post:
        return stack

    for name, mod in named():
        if not name:
            continue
        role = role_of.get(name)
        matches_pre = need_pre and any(bus._matches(h, name, role) for h in bus._handles.get("pre_forward", ()))
        matches_post = need_post and any(bus._matches(h, name, role) for h in bus._handles.get("post_forward", ()))
        if matches_pre and hasattr(mod, "register_forward_pre_hook"):
            def _mk_pre(mod_name: str, mod_role: Optional[str]):
                def _pre(_module: Any, args: Tuple[Any, ...]) -> Any:
                    ctx = bus.emit("pre_forward", target=mod_name, role=mod_role, args=args)
                    if ctx.modified:
                        return ctx.args[0] if len(ctx.args) == 1 else ctx.args
                    return None
                return _pre
            handle = mod.register_forward_pre_hook(_mk_pre(name, role))
            stack.callback(handle.remove)
        if matches_post and hasattr(mod, "register_forward_hook"):
            def _mk_post(mod_name: str, mod_role: Optional[str]):
                def _post(_module: Any, args: Tuple[Any, ...], output: Any) -> Any:
                    ctx = bus.emit("post_forward", target=mod_name, role=mod_role, args=args, output=output)
                    if ctx.modified:
                        return ctx.output
                    return None
                return _post
            handle = mod.register_forward_hook(_mk_post(name, role))
            stack.callback(handle.remove)
    return stack


@contextmanager
def model_hooks(model: Any, bus: HookBus, manifest: Optional[Mapping[str, Any]] = None):
    """Context manager that attaches ``bus`` to ``model`` and removes all hooks on exit."""
    with attach_model_hooks(model, bus, manifest):
        yield bus
