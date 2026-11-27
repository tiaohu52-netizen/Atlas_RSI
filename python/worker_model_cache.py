"""驻留已装载的模型。调用者可以限制参数量、同时驻留数及 CUDA 权重占用。"""
from __future__ import annotations

import gc
import os
import sys
from collections import OrderedDict
from itertools import chain
from typing import Any


def _limit(name, minimum):
    raw = os.environ.get(name, "").strip()
    if not raw:
        return None
    value = int(raw)
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return value


class ModelCache:

    def __init__(self) -> None:
        self._loaded: OrderedDict[tuple[str, str], Any] = OrderedDict()
        self.max_resident = _limit("ATLAS_MAX_RESIDENT_MODELS", 1)
        self.preload_limit = None

    def prepare_load(self):
        """When explicitly requested, release an LRU entry before constructing the next model."""
        if self.preload_limit is not None:
            limit = min(self.preload_limit, self.max_resident or self.preload_limit)
            while len(self._loaded) >= limit:
                _, old = self._loaded.popitem(last=False)
                self.drop(old)

    @staticmethod
    def key(spec: str, adapter: str = "") -> tuple[str, str]:
        return (spec, adapter)

    def get(self, key: tuple[str, str]) -> Any | None:
        """命中就把它标成最近使用。"""
        if key not in self._loaded:
            return None
        self._loaded.move_to_end(key)
        return self._loaded[key]

    def put(self, key: tuple[str, str], loaded: Any) -> None:
        while self.max_resident is not None and len(self._loaded) >= self.max_resident:
            _old_key, old = self._loaded.popitem(last=False)
            self.drop(old)
        self._loaded[key] = loaded

    def pop(self, key: tuple[str, str]) -> Any | None:
        return self._loaded.pop(key, None)

    def unload(self, key: tuple[str, str]) -> bool:
        loaded = self.pop(key)
        if loaded is None:
            return False
        self.drop(loaded)
        return True

    def resident(self) -> list[str]:
        """当前驻留的 spec（最久未用在前）。"""
        return [key[0] for key in self._loaded]

    @staticmethod
    def admit(loaded: Any, spec: str) -> None:
        limit = _limit("ATLAS_MAX_MODEL_PARAMS", 0)
        if limit is not None:
            count = (getattr(loaded, "manifest", {}) or {}).get("n_params")
            if type(count) is not int or count < 0:
                raise ValueError(f"模型 {spec!r} 缺少有效的 n_params，无法检查参数预算")
            if count > limit:
                raise ValueError(f"模型 {spec!r} 有 {count} 个参数，超过单模型上限 {limit}")

        raw = os.environ.get("ATLAS_DEVICE_BUDGET_SHARE", "").strip()
        if not raw:
            return
        share = float(raw)
        if not 0 < share <= 1:
            raise ValueError("ATLAS_DEVICE_BUDGET_SHARE must be in (0, 1]")
        if not hasattr(loaded.model, "parameters"):
            if str((getattr(loaded, "meta", {}) or {}).get("device", "")).split(":")[0] == "cpu":
                return
            raise ValueError(f"{spec!r} exposes no device storage to check the GPU budget")
        import torch

        # Quantized weights are persistent buffers. Count shared storage once.
        by_device = {}
        buffers = getattr(loaded.model, "buffers", None)
        for weight in chain(loaded.model.parameters(), buffers() if buffers else ()):
            if weight.device.type == "cuda":
                storage = weight.untyped_storage()
                by_device.setdefault(weight.device, {})[storage.data_ptr()] = storage.nbytes()
        for device, storages in by_device.items():
            occupied = sum(storages.values())
            free, total = torch.cuda.mem_get_info(device.index)
            budget = min(total, free + occupied) * share
            if occupied > budget:
                raise ValueError(f"{spec!r} parameter and buffer storage on {device} uses {occupied} bytes, budget {budget:g}")

    @staticmethod
    def drop(loaded: Any) -> None:
        """断开观察、关附件、丢引用、回收，再清设备缓存。"""
        loaded.detach()
        loaded.close()
        del loaded
        gc.collect()
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
