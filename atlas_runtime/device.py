"""Resolve an explicitly selected device or ask the installed Torch backend.

**默认设备不能只看「本机有 CUDA」**：认领这条 spec 的适配器可能只支持 CPU（量化读取
必须留在 CPU）。设备能力**由适配器自己声明**（`ModelAdapter.supported_devices`），
上层**不许**按适配器名 / spec 前缀 / 文件名推断。

`negotiate_device` 按适配器自己的声明选路，并把协商过程写成一条可复核的记录：
请求的设备、适配器声明的设备、最终采用的设备、试过哪几次、为什么换路。
换路不静默，拒绝不隐藏。

本模块**不做任何算术**：它只决定「这次在哪个设备上跑」并如实记账。
"""
from __future__ import annotations

import os
from typing import Any, Callable, Dict, List, Optional, Tuple


def resolve_device(name=None):
    """显式指定的设备，或问本机装好的 Torch 后端（**不问适配器能力**）。"""
    selected = name or os.environ.get("ATLAS_DEVICE")
    if selected and selected != "auto":
        return selected
    try:
        import torch
    except ImportError:
        return "cpu"
    accelerator = getattr(torch, "accelerator", None)
    if accelerator is not None and accelerator.is_available():
        return accelerator.current_accelerator().type
    return "cuda" if torch.cuda.is_available() else "cpu"


def declared_devices(adapter: Any) -> Optional[Tuple[str, ...]]:
    """适配器**自己声明**的可行设备；未声明 ⇒ `None`（未知，不是空集合）。

    只读适配器自己的声明（`declared_devices()` 或 `supported_devices`）；**不按适配器名、
    spec 前缀或文件名推断**——认领这条 spec 的适配器说什么就是什么。
    """
    getter = getattr(adapter, "declared_devices", None)
    if callable(getter):
        value = getter()
    else:
        value = getattr(adapter, "supported_devices", None)
        if callable(value):
            value = value()
    if value is None:
        return None
    return tuple(str(item) for item in value)


def _record(adapter: Any, requested: str, declared: Optional[Tuple[str, ...]]) -> Dict[str, Any]:
    """一条协商记录的骨架（字段固定，便于机器复核）。"""
    return {
        "adapter": str(getattr(adapter, "name", "") or ""),
        "requested": str(requested),
        "declared": (list(declared) if declared is not None else None),
        "selected": None,
        "status": "negotiated",
        "reason": "",
        "attempts": [],
    }


def negotiate_device(adapter: Any, requested: str, *,
                     attempt: Optional[Callable[[str], Any]] = None
                     ) -> Tuple[Any, Dict[str, Any]]:
    """协商这次执行用哪个设备 ⇒ `(结果, 协商记录)`。

    * **适配器自己声明了可行设备** ⇒ 从声明里选：请求的设备在集合内就用它；不在集合内
      就取声明的第一个，并写明「为什么没按请求的设备跑」——**不静默换路**，也**不去试**
      适配器已经说过不行的设备。
    * **适配器未声明** ⇒ 先按请求/默认试一次；适配器以设备原因拒绝
      （`adapters.base.DeviceUnsupported`）时，**显式记录这次拒绝**，再按它给出的可行
      集合重试一次——两次尝试都留在记录里。适配器拒绝却不给可行集合 ⇒ 原样失败，
      不猜、不换路。

    `attempt(device)` 是这次真正的执行（装载/前向）；它抛出的异常原样上抛，协商记录
    挂在异常的 `device_negotiation` 属性上——**失败也不丢过程**。
    """
    from .adapters.base import DeviceUnsupported

    requested = str(requested or "cpu")
    declared = declared_devices(adapter)
    record = _record(adapter, requested, declared)
    attempts: List[Dict[str, Any]] = record["attempts"]

    if declared:
        if requested in declared:
            selected = requested
            reason = "适配器 %s 声明的设备集合包含请求的设备" % record["adapter"]
        else:
            selected = declared[0]
            reason = ("适配器 %s 自己声明只支持 %s；请求的 %s 不在声明集合内 ⇒ 没有去试它"
                      % (record["adapter"], ", ".join(declared), requested))
        record.update(selected=selected, status="declared", reason=reason)
        attempts.append({"device": selected, "outcome": "selected", "reason": reason})
        if attempt is None:
            return None, record
        try:
            result = attempt(selected)
        except Exception as exc:
            setattr(exc, "device_negotiation", record)
            raise
        attempts.append({"device": selected, "outcome": "used", "reason": reason})
        return result, record

    # 未声明 ⇒ 先按请求/默认试一次。
    first_reason = "适配器未声明设备能力；先按请求/默认尝试"
    attempts.append({"device": requested, "outcome": "attempted", "reason": first_reason})
    if attempt is None:
        record.update(selected=requested, status="undeclared", reason=first_reason)
        return None, record
    try:
        result = attempt(requested)
    except DeviceUnsupported as exc:
        attempts[-1].update(outcome="rejected", reason=str(exc))
        feasible = tuple(str(item) for item in (exc.supported_devices or ()))
        if not feasible:
            record.update(status="rejected",
                          reason="适配器拒绝了 %s 且没有给出可行设备集合" % requested)
            setattr(exc, "device_negotiation", record)
            raise
        retry = feasible[0]
        reason = "适配器拒绝了 %s；按它给出的可行集合改用 %s" % (requested, retry)
        attempts.append({"device": retry, "outcome": "attempted", "reason": reason})
        try:
            result = attempt(retry)
        except Exception as retry_exc:
            setattr(retry_exc, "device_negotiation", record)
            raise
        attempts[-1]["outcome"] = "used"
        record.update(selected=retry, status="retried", reason=reason)
        return result, record
    except Exception as exc:
        attempts[-1].update(outcome="failed", reason=str(exc))
        record.update(status="failed", reason=str(exc))
        setattr(exc, "device_negotiation", record)
        raise
    attempts[-1]["outcome"] = "used"
    record.update(selected=requested, status="undeclared",
                  reason="适配器未声明设备能力；请求的设备 %s 可用" % requested)
    return result, record
