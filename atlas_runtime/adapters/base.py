"""atlas_runtime.adapters.base -- 适配器协议（**组件与模型家族之间的唯一接缝**）"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .spec import claim

# ``nn.Module`` 只出现在注解里；``from __future__ import annotations`` 下注解不求值，
# 所以这里**不在模块级导入 torch，也不造一个假 Module 兜底**（S4 惰性 + 禁止项 5）。
# 真正要跑 torch 的适配器在自己的函数里导入。


@dataclass
class RowSource:
    """评测行从哪来（**每个家族自己说**；行集口径写进每个 bundle 的 caliber）。"""
    rows_path: str = ""
    template_path: str = ""
    tokenizer_path: str = ""
    rowset: str = "?"
    body_key: str = "body"

    def rows(self, n: int = 0) -> List[Dict[str, Any]]:
        import json
        if not self.rows_path or not os.path.exists(self.rows_path):
            return []
        out = []
        with open(self.rows_path, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                out.append(json.loads(line))
                if n and len(out) >= n:
                    break
        return out

    def describe(self) -> Dict[str, Any]:
        return {"rows_path": self.rows_path, "rowset": self.rowset,
                "template_path": self.template_path, "tokenizer_path": self.tokenizer_path}


@dataclass
class Loaded:
    """适配器交给上层的全部东西。"""
    model: nn.Module
    manifest: Dict[str, Any] = field(default_factory=dict)
    meta: Dict[str, Any] = field(default_factory=dict)
    roles: Dict[str, List[str]] = field(default_factory=dict)
    row_source: Optional[RowSource] = None
    attachment: Any = None
    execution_context: Any = None
    forward_cache_contract: Any = None
    forward_cache_providers: tuple = ()

    @property
    def name(self) -> str:
        return str(self.meta.get("name") or self.manifest.get("name") or "?")

    def attach(self):
        if self.attachment is not None:
            self.attachment.attach()
        return self.attachment

    def detach(self) -> None:
        if self.attachment is not None:
            self.attachment.detach()

    def close(self) -> None:
        try:
            if self.attachment is not None:
                self.attachment.close()
        finally:
            if self.execution_context is not None:
                self.execution_context.close()
                self.execution_context = None

    def forward(self, *args, **kwargs):
        """Unified execution entry for Torch and non-Torch model objects."""
        return self.model.forward(*args, **kwargs)

    def readout(self, *args, **kwargs):
        """Unified readout entry; adapters may expose a non-Torch surface."""
        reader = getattr(self.model, "readout", None)
        if reader is None:
            raise NotImplementedError("loaded model has no readout surface")
        return reader(*args, **kwargs)


class ModelAdapter:
    """适配器协议。子类实现 `load`（必须）与可选的 `row_source` / `patch` / `describe`。"""

    #: 适配器名（CLI/注册表用）
    name: str = "base"
    #: 认的 spec 前缀（**由适配器自己声明**；拆解只在 `claims`/`location_of` 里做一次）
    kinds: tuple = ()
    #: 一句话说明（列适配器时给人看）
    summary: str = ""
    #: 本家族**是否有可挂载的增量权重 checkpoint**（LoRA 等）。
    #: 这是家族自己的事实（bonai2 有 ckpt 目录，合成夹具/HF 通用装载没有），
    #: **上层不得从模型名/spec 长相推断它**；它只说「有没有 checkpoint 源」，
    #: 不授予任何测量能力（能力只由声明与实测决定）。
    has_incremental_checkpoint: bool = False
    #: 本适配器是不是合成 / 黑盒 surface（由适配器自己声明，不由名字推断）。
    synthetic: bool = False
    #: 适配器级能力名（`readout` / `reset` …）。这是**声明**，不是测量结论；
    #: 注册表的自索引直接读它，不再按适配器名做集合判断。
    capabilities: tuple = ()

    # ---- spec 解读：判据只在 adapters/spec.py，这里只交出自己的声明 ----
    def claims(self, spec: str) -> Optional[Tuple[str, str]]:
        """这条 spec 是不是我的写法？是 ⇒ ``(scheme, location)``；不是 ⇒ ``None``。

        三条认领路径（**都不是能力判断**，只判断 spec 归谁）：
          1. 命中本适配器**自己声明**的 ``kinds`` 前缀 ⇒ 剥掉该前缀得到位置；
          2. 冒号前的头等于注册表里的适配器名 ⇒ 同样剥头得到位置；
          3. 没有前缀时，**看工件本身**（`claims_artifact`）——目录里有模型配置
             就是能被装载的模型，与它叫什么名字无关。

        读不出来就是 ``None``，由注册表给出结构化的「没有适配器认领」，**不兜底**。
        """
        return claim(str(spec), self.kinds, self.name, self.claims_artifact)

    def claims_artifact(self, location: str) -> bool:
        """裸位置（无前缀）是不是本适配器能装载的工件？默认：**不认领**。

        判据必须是**工件自身可验证的事实**（目录里有没有声明文件、文件头是什么），
        不是名字/后缀。覆写它的适配器要说清楚读的是什么。
        """
        return False

    def location_of(self, spec: str) -> str:
        """spec ⇒ 本适配器要看的位置（路径 / hub id / 家族名 / 参数）。

        不认领时原样返回（调用方应当先用注册表的 `adapter_for` 确认认领关系）。
        """
        c = self.claims(str(spec))
        return c[1] if c else str(spec)

    # ---- 匹配 ----
    def matches(self, spec: str) -> bool:
        return self.claims(str(spec)) is not None

    # ---- 装载口径（**由认这个家族的适配器说**，不由命令按 spec 长相猜）----
    def load_kwargs(self, device: str) -> Dict[str, Any]:
        """本家族装载时要带的参数（默认：不带）。

        调用方可显式提供计算精度。返回值会进入装载声明，便于复算同一组读数。
        """
        return {}

    # ---- 加载（子类必须实现）----
    def load(self, spec: str, device: str = "cpu", **kw) -> Loaded:
        raise NotImplementedError("%s 未实现 load" % type(self).__name__)

    # ---- 家族特有补丁（子类可选覆盖）：加载后、声明前调用 ----
    def patch(self, model: nn.Module) -> Dict[str, Any]:
        return {}

    def attachment(self, model: nn.Module, manifest: Dict[str, Any], **kw):
        """Optional observe-only attachment; adapters may extend, never require it."""
        return None

    def load_with_observer(self, spec: str, device: str = "cpu", *, specs=(), **kw) -> Loaded:
        loaded = self.load(spec, device=device, **kw)
        if specs:
            from ..nodes import AtlasAttachment
            loaded.attachment = AtlasAttachment(loaded.model, loaded.manifest, specs)
            loaded.attachment.attach()
        return loaded

    # ---- 评测行（子类可选覆盖）----
    def row_source(self) -> Optional[RowSource]:
        return None

    def row_source_for(self, scheme: str, location: str) -> Optional[RowSource]:
        """注册表把 spec 解析成 ``(scheme, location)`` 之后，**行集/tokenizer 从哪来**。

        默认与 `row_source()` 一致（家族级固定位置）。上层**不要**自己去拼路径：
        返回 ``None`` 就是这个家族没有 ⇒ 调用方按「缺数据」记账并明确失败。
        """
        return self.row_source()

    # ---- 增量权重（LoRA 等）的位置（**只有声明了 checkpoint 源的家族要给**）----
    def adapter_path(self, step: int) -> str:
        """本家族第 ``step`` 步增量权重的位置。

        覆写前提：`has_incremental_checkpoint` 为 True（家族自己的事实）。默认**没有**
        这个东西 ⇒ 报错说清楚是哪一个适配器、它声明了什么，让调用方把这条记成
        「该家族没有 checkpoint 源」。**不猜路径、不换默认位置**（机器路径的唯一
        解析处是 `atlas_runtime.paths`，命令入口不该自己拼）。
        """
        raise ValueError("适配器 %s 声明 has_incremental_checkpoint=%s，"
                         "没有可解析的增量权重位置（step=%d）"
                         % (self.name, self.has_incremental_checkpoint, int(step)))

    # ---- 自述 ----
    def describe(self) -> Dict[str, Any]:
        out = {"name": self.name, "kinds": list(self.kinds), "summary": self.summary,
               "has_incremental_checkpoint": self.has_incremental_checkpoint,
               "synthetic": self.synthetic,
               "capabilities": list(self.capabilities)}
        if type(self).claims_artifact is not ModelAdapter.claims_artifact:
            out["artifact_claim"] = True       # 裸位置也认（判据见 claims_artifact）
        return out


def hf_artifact_claim(location: str) -> bool:
    """裸位置（没有 scheme 前缀）**是否**是一份 HF transformers 模型工件。

    判据是**读工件**：让 transformers 自己按它自己的保存约定去这个位置找 config
    （它认不认这份文件，由它决定，本仓库不维护任何文件名/后缀名单）。
    装载模型、下载权重都不在这里发生（`local_files_only=True`）。

    返回 False 只表示「本适配器没有认领这条 spec」⇒ 由注册表给出显式的
    `no_adapter` 结果并列出查过的一切；**不是**“那就按别的格式凑合”。
    """
    loc = str(location)
    if not os.path.exists(loc):
        return False
    try:
        if os.path.isfile(loc):
            # Transformers reads a standalone config as text. Large weight or
            # executable files can be ruled out before asking it to parse JSON.
            with open(loc, "rb") as handle:
                prefix = handle.read(256)
                while prefix and not prefix.strip():
                    prefix = handle.read(256)
            if not prefix.lstrip().startswith((b"{", b"\xef\xbb\xbf{")):
                return False
        from transformers import AutoConfig, PretrainedConfig
        declared, _ = PretrainedConfig.get_config_dict(loc, local_files_only=True)
        if not isinstance(declared, dict):
            return False
        auto_map = declared.get("auto_map")
        if os.path.isdir(loc) and isinstance(auto_map, dict) and any(k.startswith("AutoModel") for k in auto_map):
            return True
        if not declared.get("model_type"):
            return False
        AutoConfig.from_pretrained(loc, local_files_only=True, trust_remote_code=False)
    except (OSError, ValueError):        # transformers 说“这里没有我能读的模型声明”
        return False
    return True
