"""atlas_runtime.adapters.base -- 适配器协议（**组件与模型家族之间的唯一接缝**）"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Tuple

from .spec import claim, split_scheme

# ``nn.Module`` 只出现在注解里；``from __future__ import annotations`` 下注解不求值，
# 所以这里**不在模块级导入 torch，也不造一个假 Module 兜底**（S4 惰性 + 禁止项 5）。
# 真正要跑 torch 的适配器在自己的函数里导入。


class DeviceUnsupported(RuntimeError):
    """适配器拒绝某个执行设备（**它自己**给的拒绝，不是调用方猜的）。

    ``supported_devices`` 是这个适配器给出的**可行设备集合**：上层据此显式记录
    这次拒绝、并改用它给的集合重试。没有这个集合 ⇒ 调用方不得替它猜（见
    `atlas_runtime.device.negotiate_device`）。
    """

    def __init__(self, message: str, *, supported_devices: Iterable[str] = ()) -> None:
        super().__init__(message)
        self.supported_devices = tuple(str(item) for item in supported_devices)


# --------------------------------------------------------------------- 摄取状态
#: 摄取面（spec → 工件 → 权重）的**类型化状态**。只有这三种，没有第四种，
#: 也不折成 0 / false / 空数组：缺口是**边**，不是「少一个模块」。
INGEST_MISSING = "missing"
INGEST_NEEDS_BACKEND = "needs_backend"
INGEST_UNDETERMINED = "undetermined"


# --------------------------------------------------------------------- 执行能力自述
#: 执行能力自述的状态词：`ready` = 这次能进执行路径；`not_ready` = 进不去。
#: 进不去时 manifest 必须同时给出原因（缺失不折叠，不写成 false / 0 / 空）。
EXECUTION_READY = "ready"
EXECUTION_NOT_READY = "not_ready"

#: 执行能力自述的固定键（**每个适配器的 manifest 都写这三个键**，形状一致）。
EXECUTION_KEYS = ("status", "surface", "reason")


def execution_declaration(status: str, *, surface: Iterable[str] = (),
                          reason: Optional[str] = None, **extra: Any) -> Dict[str, Any]:
    """写出**同一形状**的执行能力自述（适配器层的唯一写法）。

    三个键固定不变：

    * ``status`` —— 这次能不能进执行路径（`ready` / `not_ready`）；
    * ``surface`` —— 这次能用的执行面（面名列表）；
    * ``reason`` —— 进不去时的原因；进得去时是空缺（`None`）。

    进不去必须给出原因；额外事实（设备、张量数、架构…）跟在三个键之后，
    形状不变。
    """
    state = str(status)
    if state not in (EXECUTION_READY, EXECUTION_NOT_READY):
        raise ValueError("执行能力自述的状态词只能是 %r / %r，收到 %r"
                         % (EXECUTION_READY, EXECUTION_NOT_READY, state))
    if state == EXECUTION_NOT_READY and not str(reason or "").strip():
        raise ValueError("不能进执行路径的适配器必须自述原因（不折成 false / 0 / 空）")
    return {"status": state,
            "surface": [str(item) for item in surface],
            "reason": (str(reason) if state == EXECUTION_NOT_READY else None),
            **extra}


def _as_edge(item: Any) -> "MissingEdge":
    """把各种形态的缺口描述折成一条 MissingEdge（不丢字段）。"""
    if isinstance(item, MissingEdge):
        return item
    if isinstance(item, dict):
        return MissingEdge(edge=str(item.get("edge") or ""),
                           reaches=str(item.get("reaches") or ""),
                           reason=str(item.get("reason") or ""))
    return MissingEdge(edge=str(item), reaches="")


@dataclass(frozen=True)
class MissingEdge:
    """缺口是**边**：缺的那一端接不到谁身上。

    「缺一个模块」不是 Atlas 的口径；「missing edge: X reaches Y」才是。
    """

    edge: str
    reaches: str
    reason: str = ""

    def describe(self) -> str:
        text = "missing edge: %s reaches %s" % (self.edge, self.reaches)
        if self.reason:
            text = text + " (%s)" % self.reason
        return text

    def to_dict(self) -> Dict[str, Any]:
        return {"edge": self.edge, "reaches": self.reaches, "reason": self.reason}


class IngestRefusal(ValueError):
    """Atlas 自己的摄取拒绝：**类型化状态 + 缺失边**。

    第三方异常（ImportError / KeyError / …）**不作为 Atlas 的状态交出去**：
    本类才是 Atlas 的口径（status 取上面的 INGEST_*），消息以状态词开头，
    缺口按 missing edge 逐条命名。worker 的 error 行会带上 exc.hint / exc.where，
    所以「缺什么、缺到谁身上、怎么补」都在收据里看得见。
    """

    status = INGEST_UNDETERMINED

    def __init__(self, reason: str, *, edges: Iterable[Any] = (), where: str = "",
                 hint: str = "", detail: Optional[Dict[str, Any]] = None) -> None:
        self.reason = str(reason)
        self.edges = tuple(_as_edge(item) for item in (edges or ()))
        self.where = str(where)
        self.hint = str(hint)
        self.detail = dict(detail or {})
        super().__init__(self.describe())

    def describe(self) -> str:
        parts = ["%s: %s" % (self.status, self.reason)]
        parts.extend(edge.describe() for edge in self.edges)
        return "；".join(parts)

    def to_dict(self) -> Dict[str, Any]:
        return {"status": self.status, "reason": self.reason,
                "missing_edges": [edge.to_dict() for edge in self.edges],
                "where": self.where, "hint": self.hint, "detail": dict(self.detail)}


class MissingInput(IngestRefusal):
    """工件**缺东西**（权重文件 / config / 分片）⇒ missing（要补的是工件本身）。"""

    status = INGEST_MISSING


class NeedsBackend(IngestRefusal):
    """缺**后端**（可选依赖 / 驱动）⇒ needs_backend（要补的是环境）。"""

    status = INGEST_NEEDS_BACKEND


class UndeterminedArtifact(IngestRefusal):
    """读不出来**又说不清缺什么** ⇒ undetermined（不猜、不折成 0 / false）。"""

    status = INGEST_UNDETERMINED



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
    #: 本适配器**自己声明**的可行执行设备。``None`` = 未声明（能力未知）。
    #: **只有适配器自己说**：上层不许按适配器名 / spec 前缀 / 文件名推断它。
    #: 未声明时上层按请求/默认先试一次，并在适配器以设备原因拒绝时**显式记录**这次
    #: 拒绝、按它给出的可行集合重试（见 `atlas_runtime.device.negotiate_device`）。
    supported_devices: Optional[Tuple[str, ...]] = None
    #: 本适配器**自己声明**的执行面（与 `execution_declaration` 同一形状，固定三键）。
    #: 类级事实：不装载工件也能读，`atlas capability` 面就按它判「这次能不能进执行路径」；
    #: 装载时按工件追加事实（设备、张量数……），三键不变。
    execution: Optional[Dict[str, Any]] = None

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

    # ---- 设备能力（**由适配器自己声明**）----
    def declared_devices(self) -> Optional[Tuple[str, ...]]:
        """本适配器自己声明的可行设备；未声明 ⇒ ``None``（未知，不是空集合）。

        可以声明成类属性（``supported_devices = ("cpu",)``），也可以声明成同名方法
        （需要按工件内容算的时候）。**声明不了就是不知道** —— 上层据此按请求/默认先试，
        而不是替适配器猜它能在哪儿跑。
        """
        value = self.supported_devices
        if callable(value):
            value = value()
        if value is None:
            return None
        return tuple(str(item) for item in value)

    # ---- 执行面（**由适配器自己声明**）----
    def declared_execution(self) -> Optional[Dict[str, Any]]:
        """本适配器自己声明的执行面；没声明 ⇒ `None`（未知，不是「能」也不是「不能」）。

        形状与 `execution_declaration` 完全一致（`status` / `surface` / `reason`）；
        进不去却不说原因不是合法自述，按同一口径拒绝。
        """
        value = self.execution
        if value is None:
            return None
        declared = dict(value)
        status = str(declared.get("status") or "")
        if status not in (EXECUTION_READY, EXECUTION_NOT_READY):
            raise ValueError("适配器 %s 的 execution 状态词只能是 %r / %r，收到 %r"
                             % (self.name, EXECUTION_READY, EXECUTION_NOT_READY, status))
        if status == EXECUTION_NOT_READY and not str(declared.get("reason") or "").strip():
            raise ValueError("适配器 %s 自述 %r 却没有 reason（不折成 false / 0 / 空）"
                             % (self.name, EXECUTION_NOT_READY))
        declared["status"] = status
        declared["surface"] = [str(item) for item in (declared.get("surface") or ())]
        declared["reason"] = (str(declared["reason"]) if status == EXECUTION_NOT_READY else None)
        return declared

    def execution_for_load(self, **extra: Any) -> Dict[str, Any]:
        """装载时写进 manifest 的执行面自述：类级三键 + 这次工件的额外事实。

        `extra` 只追加事实（设备、张量数……），不改 `status` / `surface` / `reason`。
        """
        declared = self.declared_execution()
        if declared is None:
            raise ValueError("适配器 %s 没有声明 execution（装载时无从写出执行面）" % self.name)
        payload = {key: value for key, value in extra.items() if value is not None}
        return {**declared, **payload}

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

    # ---- 拒绝理由（**每个适配器自己说**，注册表只负责汇总）----
    def artifact_refusal(self, location: str) -> str:
        """裸位置为什么没被本适配器认领（读工件得到的事实；没有就说没有）。

        默认不读工件 ⇒ 空串。读工件的适配器覆写它，把**工件事实**说出来
        （不是猜、不是「大概是格式不对」）。
        """
        return ""

    def refusal_reason(self, spec: str) -> str:
        """本适配器**为什么没有认领**这条 spec（一句话，给使用者看）。

        默认口径说清「本适配器认什么 / 这条 spec 落在哪一边 / 差在哪」；
        读工件的适配器在 artifact_refusal 里给出**工件事实**。
        """
        text = str(spec)
        kinds = ", ".join(self.kinds) or "(没有前缀写法)"
        head, sep, _rest = split_scheme(text)
        if sep:
            return "spec 用的是 %r 前缀；本适配器只认 %s" % (head, kinds)
        if type(self).claims_artifact is not ModelAdapter.claims_artifact:
            detail = self.artifact_refusal(text)
            if detail:
                return "裸位置 %r：%s" % (text, detail)
            return "裸位置 %r：读了工件也没认领" % text
        return "裸位置 %r：本适配器只认前缀写法 %s，不读裸工件" % (text, kinds)

    # ---- 自述 ----
    def describe(self) -> Dict[str, Any]:
        out = {"name": self.name, "kinds": list(self.kinds), "summary": self.summary,
               "has_incremental_checkpoint": self.has_incremental_checkpoint,
               "synthetic": self.synthetic,
               "capabilities": list(self.capabilities),
               "execution": self.declared_execution()}
        if type(self).claims_artifact is not ModelAdapter.claims_artifact:
            out["artifact_claim"] = True       # 裸位置也认（判据见 claims_artifact）
        return out

def hf_artifact_claim_detail(location: str) -> Tuple[bool, str]:
    """裸位置（没有 scheme 前缀）**是否**是一份 HF transformers 模型工件。

    ⇒ (认不认, **为什么**)。判据是**读工件**：让 transformers 自己按它自己的
    保存约定去这个位置找 config（它认不认这份文件，由它决定，本仓库不维护任何
    文件名/后缀名单）。装载模型、下载权重都不在这里发生（local_files_only=True）。

    返回 False 只表示「本适配器没有认领这条 spec」⇒ 由注册表给出显式的
    no_adapter 结果并列出查过的一切与**逐个适配器的拒绝理由**；
    **不是**「那就按别的格式凑合」。
    """
    loc = str(location)
    if not loc:
        return False, "位置是空串"
    if not os.path.exists(loc):
        return False, "位置 %s 在本机不存在" % loc
    if os.path.isfile(loc):
        # Transformers reads a standalone config as text. Large weight or
        # executable files can be ruled out before asking it to parse JSON.
        try:
            with open(loc, "rb") as handle:
                prefix = handle.read(256)
                while prefix and not prefix.strip():
                    prefix = handle.read(256)
        except OSError as exc:
            return False, "读不了 %s：%s" % (loc, exc)
        if not prefix.lstrip().startswith((b"{", b"\xef\xbb\xbf{")):
            return False, "%s 不是 JSON 文本（transformers 读不了它当模型声明）" % loc
    try:
        from transformers import AutoConfig, PretrainedConfig
        declared, _ = PretrainedConfig.get_config_dict(loc, local_files_only=True)
        if not isinstance(declared, dict):
            return False, "transformers 在 %s 读到的不是声明字典" % loc
        if not declared:
            return False, "%s 里没有模型声明文件（transformers 在这里读不到 config）" % loc
        auto_map = declared.get("auto_map")
        if os.path.isdir(loc) and isinstance(auto_map, dict) and any(
                k.startswith("AutoModel") for k in auto_map):
            return True, "目录里有 auto_map（transformers 自带模型类）"
        if not declared.get("model_type"):
            return False, "%s 的声明里没有 model_type" % loc
        AutoConfig.from_pretrained(loc, local_files_only=True, trust_remote_code=False)
    except (OSError, ValueError):        # transformers 说「这里没有我能读的模型声明」
        return False, "transformers 说这里没有能读的模型声明（不是 JSON 声明 / 声明不可用）"
    return True, "transformers 在 %s 读到了模型声明" % loc


def hf_artifact_claim(location: str) -> bool:
    """裸位置（没有 scheme 前缀）**是否**是一份 HF transformers 模型工件（只看判据）。"""
    return hf_artifact_claim_detail(location)[0]

# --------------------------------------------------------------------- 设备口径
# 本机有没有可用的 CUDA 运行时（问后端，不问名字）。
def _cuda_available() -> bool:
    try:
        import torch
    except ImportError:
        return False
    try:
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def resolve_request_device(request: Optional[Dict[str, Any]], session_device: str) -> str:
    """请求里的 device 字段：要么被**采用**，要么被**点名拒绝**——绝不静默丢弃。

    这是 Atlas 的「不静默替换」在设备上的形态：调用方写了 device 就说明它要
    在这个设备上跑；不采用就必须说出来（抛 DeviceUnsupported），不能悄悄换一个
    设备执行、还照样发一张写着别的设备的收据。

    返回值是**要用的设备**。请求没写 device ⇒ 沿用本次运行的设备。
    """
    asked = None
    if isinstance(request, dict):
        asked = request.get("device")
    if asked is None:
        return str(session_device)
    asked = str(asked).strip()
    if not asked or asked == "auto":
        return str(session_device)
    current = str(session_device)
    if asked == current:
        return asked
    if asked.split(":")[0] == current.split(":")[0]:
        return asked              # 同一个设备家族的另一种写法（cuda / cuda:0）
    if asked.split(":")[0] == "cuda" and not _cuda_available():
        raise DeviceUnsupported(
            "请求的设备 %r 本机用不了（没有可用的 CUDA 运行时）；"
            "不能静默换成别的设备执行" % asked,
            supported_devices=(current,))
    return asked
