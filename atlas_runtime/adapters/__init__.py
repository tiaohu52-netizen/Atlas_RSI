"""atlas_runtime.adapters -- **模型适配器层**（换模型 = 加一个适配器，不是加一个脚本）

问题：以前的跑批脚本把「加载哪个模型、怎么挂家族特有的补丁、行从哪来、
显存怎么守、怎么聚合成快照」各自抄了一遍 ⇒ 换家族要改 N 个脚本。

现在这些全部收进**适配器**：
  * 一个适配器负责：**怎么把模型变成可前向的模块树** + **怎么声明** + **评测行从哪来** + **家族特有补丁**。
  * 探针只依赖适配器暴露的**角色表**（角色 → 模块路径），不认家族名。
  * 适配器进注册表（`registry.py`），CLI 按 spec 自动解析。

契约（探针真正需要的东西，就这四样）::

    Loaded(model, manifest, meta, roles)
      model     可前向的模块树
      manifest  声明（角色 → 模块路径 + 能力 + 参数量）
      roles     角色 → 模块路径（探针挂钩子用）
      meta      名字/来源/设备/行集等
"""
from __future__ import annotations

from .base import (EXECUTION_KEYS, EXECUTION_NOT_READY, EXECUTION_READY, INGEST_MISSING,
                   INGEST_NEEDS_BACKEND, INGEST_UNDETERMINED, IngestRefusal,
                   Loaded, MissingEdge, MissingInput, ModelAdapter, NeedsBackend, RowSource,
                   UndeterminedArtifact, execution_declaration, resolve_request_device)
from .registry import (NO_ADAPTER, RESOLVED, UNAVAILABLE, AdapterUnavailable, NoAdapterClaims,
                       SpecResolution, UnknownAdapter, UnavailableAdapter, adapter_for,
                       artifact_declaration, available, compose, self_index, get, load,
                       load_observed,
                       model_identity, register, reset, resolve, location, unavailable)

__all__ = ["Loaded", "ModelAdapter", "RowSource", "SpecResolution", "NoAdapterClaims",
           "AdapterUnavailable", "UnknownAdapter", "UnavailableAdapter", "RESOLVED", "NO_ADAPTER",
           "UNAVAILABLE", "IngestRefusal", "MissingInput", "NeedsBackend", "UndeterminedArtifact",
           "MissingEdge", "INGEST_MISSING", "INGEST_NEEDS_BACKEND", "INGEST_UNDETERMINED",
           "EXECUTION_KEYS", "EXECUTION_READY", "EXECUTION_NOT_READY", "execution_declaration",
           "resolve_request_device", "adapter_for", "artifact_declaration", "available",
           "compose",
           "unavailable", "self_index", "get", "load", "register", "resolve", "location",
           "load_observed", "load_model", "declare_model", "model_identity", "reset"]


def load_model(spec: str, device: str = "cpu", **kw):
    """旧 `loaders.load_model` 的替代（**旧入口已删，这里是唯一的装载方式**）。"""
    obj = load(spec, device=device, **kw)
    return obj.model, obj.meta


def declare_model(model, name: str = "", extra=None):
    """旧 `declaration.declare` 的统一入口（声明只有一份实现）。"""
    from ..declaration import declare
    return declare(model, name=name, extra=extra)
