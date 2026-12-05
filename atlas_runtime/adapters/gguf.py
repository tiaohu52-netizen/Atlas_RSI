"""Generic GGUF CPU adapter.

The adapter reads the GGUF container index, then **builds an executable causal
module** from it (see atlas_runtime.gguf_module): the container metadata and
tensor names decide the architecture, the payloads are decoded with the
ggml-standard block layout, and the result is a real torch Module whose
parameters can be enumerated, edited and run.

A GGUF that cannot be executed is **not** papered over: the adapter raises a
structured refusal (message starts with "needs_backend:" plus the list of
missing facts) instead of advertising an executable model it cannot run.
"""
from __future__ import annotations

import os
from typing import Any, Dict, Optional

# 重依赖在真正用到它们的函数里导入（S4：导入期不碰 torch / numpy）。
# GGUF 的容器索引读取本身是纯 stdlib，缺框架时这个适配器仍应可被发现与解析。

from .. import data_tables, gguf_module, weights
from ..declaration import declare
from .base import EXECUTION_READY, Loaded, ModelAdapter, execution_declaration


def _tensor_type(ggml_type: int) -> Dict[str, Any]:
    """GGML 类型号 ⇒ 容器表里的编码事实（类型号只在数据里，不在代码里）。"""
    for item in data_tables.entries("gguf_container", "tensor_types"):
        if int(item["ggml_type"]) == int(ggml_type):
            return item
    raise ValueError("unsupported GGUF quantization type %d；容器表 tensor_types 未登记它"
                     % int(ggml_type))


class GGUFAdapter(ModelAdapter):
    name = "gguf"
    kinds = ("gguf:",)
    summary = "通用 GGUF 容器（CPU 索引、按家族装成可前向的因果模块）"
    #: 本适配器**自己声明**只支持 CPU（量化读取必须留在 CPU）。
    #: 这是家族自己的事实：上层据此选默认设备，而不是按名字/前缀/文件名猜。
    supported_devices = ("cpu",)
    #: 适配器级能力：能前向、能读出。**不声明**没做到的设备或家族。
    capabilities = ("forward", "readout")
    execution = execution_declaration(EXECUTION_READY, surface=["forward", "logits", "past_key_values", "parameters"])

    def claims_artifact(self, location: str) -> bool:
        if not os.path.isfile(location):
            return False
        try:
            return weights.container_kind(location) == "gguf"
        except (OSError, ValueError):
            return False

    # 裸位置为什么没被 GGUF 适配器认领（工件事实；不改任何装载 / 解码逻辑）。
    def artifact_refusal(self, location: str) -> str:
        loc = str(location)
        if not os.path.isfile(loc):
            return "不是文件（GGUF 是单文件容器）"
        try:
            kind = weights.container_kind(loc)
        except (OSError, ValueError) as exc:
            return "读不出容器头：%s: %s" % (type(exc).__name__, exc)
        if kind != "gguf":
            return "容器头说它是 %r，不是 GGUF" % (kind or "未知容器")
        return ""

    def load(self, spec: str, device: str = "cpu", **kw) -> Loaded:
        if str(device) != "cpu":
            raise ValueError("通用 GGUF 适配器当前只支持 CPU；量化读取必须显式保持在 CPU")
        resolution = self.claims(spec)
        if resolution is None:
            raise ValueError("GGUF adapter does not claim %r" % spec)
        uri = self.location_of(spec)
        metadata, tensors, data_start = gguf_module.read_container(uri)
        # 家族 / 元数据事实 / 张量 / 载荷任一处不成立 ⇒ 结构化拒绝（不猜、不兜底）。
        model, facts = gguf_module.build_model(uri, metadata, tensors, data_start,
                                               dtype=kw.get("dtype"))
        name = metadata.get("general.name") or os.path.basename(uri)
        conventions = sorted(key for key, source in (facts["fact_sources"] or {}).items()
                             if source.get("source") == "convention-default")
        man = declare(model, name=name, extra={
            "spec": spec, "device": device, "adapter": self.name,
            "container": "gguf",
            "architecture": facts["facts"],
            "architecture_facts": facts["fact_sources"],
            "artifact": {"uri": uri, "architecture": facts["architecture"],
                         "data_start": int(data_start), "layout": facts["layout"],
                         "tensor_count": len(tensors)},
            "gguf": {"layout": facts["layout"], "tensor_plan": facts["tensor_plan"],
                     "unmapped_tensors": facts["unmapped_tensors"],
                     "convention_defaults": conventions},
        })
        capabilities = dict(man.get("capabilities") or {})
        capabilities.update({"execution": True, "readout": True, "parameter_surface": True})
        man["capabilities"] = capabilities
        man["execution"] = self.execution_for_load(
            device=device, tensor_count=len(tensors),
            architecture=facts["architecture"], layout=facts["layout"],
            convention_defaults=conventions)
        return Loaded(model=model, manifest=man,
                      meta={"name": name, "spec": spec, "device": device,
                            "adapter": self.name, "uri": uri,
                            "architecture": facts["architecture"],
                            "layout": facts["layout"],
                            "architecture_facts": facts["facts"],
                            "convention_defaults": conventions},
                      roles=man.get("roles") or {}, row_source=None)
