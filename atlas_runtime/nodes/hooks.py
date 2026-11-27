# -*- coding: utf-8 -*-
"""钩子归属：一次附着会话内注册的所有 hook handle 统一登记、统一移除。"""
from __future__ import annotations

from typing import Any, Callable, List



class HookSession:
    """一次附着会话内的钩子归属：统一登记、统一移除（异常安全）。

    句柄按注册顺序保存；:meth:`remove` 全部移除并清空，``remove`` 可以重复调用，
    所以 ``attach`` 失败时的回滚与正常 ``close`` 走同一条路径。
    """

    def __init__(self):
        self.handles: List[Any] = []
        self.attached = False

    def forward(self, module: nn.Module, fn: Callable) -> None:
        """登记一个 forward hook（返回值被忽略 ⇒ 只观测，不改输出）。"""
        self.handles.append(module.register_forward_hook(fn))

    def pre(self, module: nn.Module, fn: Callable) -> None:
        """登记一个 forward_pre hook（可用于只读观测入参或改写入参）。"""
        self.handles.append(module.register_forward_pre_hook(fn))

    def backward(self, module: nn.Module, fn: Callable) -> None:
        """登记一个 full backward hook（梯度观测）。"""
        self.handles.append(module.register_full_backward_hook(fn))

    def remove(self) -> None:
        """移除全部句柄；单个句柄失败不影响其它句柄被移除。"""
        for handle in self.handles:
            try:
                handle.remove()
            except Exception:
                pass
        self.handles.clear()
        self.attached = False

    def __len__(self) -> int:
        return len(self.handles)

    def __enter__(self) -> "HookSession":
        self.attached = True
        return self

    def __exit__(self, exc_type, exc, tb):
        self.remove()
        return False