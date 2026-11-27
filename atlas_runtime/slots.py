"""atlas_runtime.slots -- **扩展槽**：不属于模型本身、但影响模型的东西

LoRA / adapter / n-gram 表 / 外部候选表 / 引导解码器 / 辅助损失 / 教师 —— 全是同一种对象：
一个声明自己「挂哪、怎么生效、能被谁测到、怎么计量」的插件。

**为什么必须是槽而不是"数据"**：
  n-gram 表今天被当成"要塞进 prompt 的数据"，于是只能走"上下文注入"这条死路；
  作为槽，它必须回答"它在模型内以什么形式存在"（例如：模型内部本来就有的那条
  行内 n-gram 查表通路 pc_*，把它的表从行内 3-gram 换成全书真人表）⇒ 才有可实现的注入点。

**槽的四个必答问题**（缺一不可，否则等于不可观测）：
  1. attach  : 挂在哪个槽位（角色 / 层 / 位置轴 / 目标项）
  2. effect  : 怎么生效（前向改写 / 目标改写 / 采样改写）
  3. visible : 能被哪些探针测到（否则它对判决不可见）
  4. metric  : 它对判决的贡献怎么归因
"""
from __future__ import annotations

import json
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional


@dataclass
class SlotSpec:
    """槽的声明（可序列化 ⇒ 可从 yaml/json 装载）。"""
    key: str                              # 槽 id，如 'lora.s2000' / 'ngram.fullbook'
    kind: str                             # lora | adapter | ngram_table | decoder_constraint | aux_loss | teacher | other
    attach: Dict[str, Any] = field(default_factory=dict)   # {'role':..., 'layers':..., 'position_axis':..., 'target':...}
    effect: str = "forward"               # forward | objective | sampling | none
    applies_at: str = "both"              # train | inference | both
    visible: List[str] = field(default_factory=list)       # 能被哪些探针/判据看见
    metric: Dict[str, Any] = field(default_factory=dict)   # 归因口径
    params: Dict[str, Any] = field(default_factory=dict)   # 实例参数（step / n / path ...）
    note: str = ""

    def to_dict(self) -> dict:
        return {"key": self.key, "kind": self.kind, "attach": dict(self.attach),
                "effect": self.effect, "applies_at": self.applies_at,
                "visible": list(self.visible), "metric": dict(self.metric),
                "params": dict(self.params), "note": self.note}

    @staticmethod
    def from_dict(d: dict) -> "SlotSpec":
        return SlotSpec(key=d["key"], kind=d.get("kind", "other"), attach=d.get("attach") or {},
                        effect=d.get("effect", "forward"), applies_at=d.get("applies_at", "both"),
                        visible=list(d.get("visible") or []), metric=d.get("metric") or {},
                        params=d.get("params") or {}, note=d.get("note", ""))


def _require_param(p: Dict[str, Any], name: str, slot_key: str) -> Any:
    """槽的声明参数缺失 ⇒ 明确报错，不折叠成发明默认值（PY-6：缺失不折叠）。

    混合权重 / 容差 / 量化配置 / 设备这类参数是**测量口径的一部分**：缺了就是声明不完整，
    不能由实现侧猜一个数顶上——猜出来的读数无法归因到声明，也不能被复算。
    调用方要默认值，就在调用方显式写出来（与 CLI 去默认化同一口径）。
    """
    if name not in p or p[name] is None:
        raise ValueError(
            "槽 %r 缺少声明参数 %r：该参数属于测量口径，必须由调用方显式给出，"
            "实现不提供默认值（缺失不折叠，不猜）" % (slot_key, name))
    return p[name]


class Slot:
    """槽基类：子类实现 attach/detach；注册表负责统一装载与注入。"""

    kind = "other"

    def __init__(self, spec: SlotSpec):
        self.spec = spec
        self.handles: List[Any] = []

    # 子类实现
    def attach(self, model, manifest) -> None:
        raise NotImplementedError

    def detach(self) -> None:
        for h in self.handles:
            try:
                h.remove()
            except Exception:
                pass
        self.handles = []

    def contributes_to(self, bundle_key: str) -> bool:
        return bundle_key in self.spec.visible or not self.spec.visible

    def summary(self) -> dict:
        return dict(self.spec.to_dict(), attached=bool(self.handles))


class SlotRegistry:
    """槽的注册与装载。**统一入口**：任何新外挂件只需实现 Slot 子类 + 声明 spec。"""

    def __init__(self):
        self.specs: Dict[str, SlotSpec] = {}
        self.instances: Dict[str, Slot] = {}
        self._builders: Dict[str, Callable[[SlotSpec], Slot]] = {}

    # ---- 注册 ----
    def register(self, spec: SlotSpec, builder: Optional[Callable[[SlotSpec], Slot]] = None) -> SlotSpec:
        self.specs[spec.key] = spec
        if builder is not None:
            self._builders[spec.kind] = builder
        return spec

    def register_builder(self, kind: str, builder: Callable[[SlotSpec], Slot]) -> None:
        self._builders[kind] = builder

    # ---- 装载 ----
    def load(self, key: str, model, manifest) -> Slot:
        if key not in self.specs:
            raise KeyError("未注册的槽: %r（已注册: %s）" % (key, ", ".join(self.specs)))
        spec = self.specs[key]
        builder = self._builders.get(spec.kind)
        if builder is None:
            raise KeyError("槽类型 %r 没有 builder（已注册: %s）"
                           % (spec.kind, ", ".join(self._builders)))
        inst = builder(spec)
        inst.attach(model, manifest)
        self.instances[key] = inst
        return inst

    def load_all(self, model, manifest) -> List[Slot]:
        out = []
        for k in self.specs:
            if self.specs[k].applies_at in ("both", "train", "inference"):
                out.append(self.load(k, model, manifest))
        return out

    def detach_all(self) -> None:
        for s in self.instances.values():
            s.detach()
        self.instances = {}

    def manifest(self) -> List[dict]:
        return [s.summary() for s in self.instances.values()]

    # ---- 持久化 ----
    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump({"slots": {k: v.to_dict() for k, v in self.specs.items()}}, fh,
                      ensure_ascii=False, indent=1)

    @staticmethod
    def load_specs(path: str) -> Dict[str, SlotSpec]:
        with open(path, encoding="utf-8") as fh:
            d = json.load(fh)
        return {k: SlotSpec.from_dict(v) for k, v in (d.get("slots") or {}).items()}


class NGramTableSlot(Slot):
    """n-gram 候选表槽（**声明型**：本运行时只负责让"表"成为一等的可计量对象）。

    它是"表在模型内以什么形式存在"的落点：
      · 现状实现 = 模型内部已有的行内 3-gram 通路（K=32）
      · 目标实现 = 把那条通路的表换成全书真人 n-gram（不占 context、不抢注意力）
    本类不自己实现查表，只保证：**表有 id、有口径、有可见的探针、能被判据引用**。
    """

    kind = "ngram_table"

    def attach(self, model, manifest) -> None:
        self.handles = []          # 声明型槽：无运行时钩子

    def summary(self) -> dict:
        d = dict(self.spec.to_dict(), attached=True, mode="declarative")
        d["supply_axis"] = self.spec.params.get("supply_scope", "train")
        return d


class LoRASlot(Slot):
    """LoRA 槽：**复用既有实现**（atlas_forward.LoRA），不重写。

    之所以是槽：它挂在一组具体模块上（attach 里有 module 名列表），
    并且能被 lora_ratio / lora_cos 两个探针看见 ⇒ 可计量。
    """

    kind = "lora"

    def __init__(self, spec: SlotSpec, lora_impl=None):
        super().__init__(spec)
        self._impl_cls = lora_impl

    def attach(self, model, manifest) -> None:
        if self._impl_cls is None:
            self.handles = []
            return
        if "step" not in self.spec.params:
            raise ValueError("lora 槽 %s 的 params 里没有 step：挂哪一步要由登记槽的人说，"
                             "这里不默认某个步数" % self.spec.key)
        impl = self._impl_cls(model, int(self.spec.params["step"]))
        self._lora = impl
        self.handles = list(getattr(impl, "hooks", []))

    def detach(self) -> None:
        impl = getattr(self, "_lora", None)
        if impl is not None and hasattr(impl, "remove"):
            impl.remove()
        super().detach()


class NGramGuidanceSlot(Slot):
    """**n-gram 候选表槽**：把真人候选表挂进模型**自己的输出分布**。

    形态：``effect=forward``（不改任何权重；只在 lm_head 的输出上按表加权）。
    公式：``log p' ∝ (1−lam)·log p_模型 + lam·log p_表``
    ⇒ 模型给可达性、表给目标分布；``lam=0`` 只有模型，``lam=1`` 只有表。

    为什么要挂在 lm_head 而不是"塞进 prompt"：塞进 prompt 是**换输入**（模型没变，
    读数变的是上下文）；挂在这里是**换模型的输出分布**（模型内部通路被改写），
    联合挂载（表 + LoRA）时两个干预在**同一次前向**里同时在位 ⇒ 交互项是模型自己给的。
    """

    kind = "ngram_table"

    def __init__(self, spec: SlotSpec):
        super().__init__(spec)
        from .ngram_table import NgramTable
        p = spec.params
        self.table = NgramTable.load(p["table"])
        self.lam = float(_require_param(p, "lam", spec.key))
        self.eps = float(_require_param(p, "eps", spec.key))
        self._batch_ids = ContextVar("ngram_guidance_ids", default=None)
        self._torch = None
        self.enabled = True          # 臂之间开关（联合臂里与其它挂载物同时在位）
        self.stats: Dict[str, Any] = {}

    # ---- 批次上下文（查表要用模型自己的 token）----
    def set_batch(self, ids) -> None:
        self._batch_ids.set(ids)

    @property
    def _ids(self):
        return self._batch_ids.get()

    def attach(self, model, manifest) -> None:
        import torch
        self._torch = torch
        from .output_head import attach_token_intervention
        super().detach()
        hook = self._hook()
        self.handles = attach_token_intervention(model, manifest, self.spec.attach or {}, lambda scores: hook(None, (), scores),
                                                 lambda: self._ids is not None and self.enabled)

    def detach(self) -> None:
        self._batch_ids = ContextVar("ngram_guidance_ids", default=None)
        super().detach()

    def _plans(self):
        from .ngram_table import plan_guidance
        if self._ids is None:
            return []
        arr = self._ids.detach().to("cpu").numpy()
        if arr.ndim == 1:
            arr = arr[None, :]
        return [plan_guidance(self.table, arr[b].tolist()) for b in range(arr.shape[0])]

    def _hook(self):
        def fn(mod, inp, out):
            from .ngram_table import apply_guidance
            if self._ids is None or not self.enabled:
                return out
            torch = self._torch
            logits = out if torch.is_tensor(out) else (
                out[0] if isinstance(out, (tuple, list)) and out else None)
            if logits is None:
                return out
            self.stats = apply_guidance(logits, self._plans(), lam=self.lam, eps=self.eps)
            return out
        return fn

    def summary(self) -> dict:
        d = dict(self.spec.to_dict(), attached=bool(self.handles),
                 n_keys=self.table.n_keys, n_pairs=self.table.n_pairs,
                 table_digest=self.table.meta.get("digest", ""),
                 lam=self.lam, eps=self.eps)
        return d


# --------------------------------------------------------------------- 增量注入器
class DeltaInjector:
    """把 (A, B, scale) 形态的增量挂到一批模块的**输出**上（可整体开/关）。

    这就是「适配器」在运行时里的最小实现：不碰权重，只在模块输出上加一项
    ⇒ 挂上/摘下都能逐位回到原状态 ⇒ 可做**联合挂载**（多组同时挂）与交互项计算。
    """

    def __init__(self, model, items):
        self.model = model
        self.items = list(items or [])
        self.handles: List[Any] = []

    def attach(self) -> int:
        import torch
        mods = dict(self.model.named_modules())
        n = 0
        for nm, A, B, s in self.items:
            m = mods.get(nm)
            if m is None:
                continue

            def fn(mod, inp, out, A=A, B=B, s=s):
                x = inp[0]
                delta = ((x @ A.T) @ B.T) * s
                return out + delta
            self.handles.append(m.register_forward_hook(fn))
            n += 1
        return n

    def detach(self) -> None:
        for h in self.handles:
            try:
                h.remove()
            except Exception:
                pass
        self.handles = []

    def summary(self) -> dict:
        return {"n_modules": len(self.items), "attached": bool(self.handles)}


_LORA_CACHE: Dict[Any, Any] = {}


def load_lora_factors(ckpt: str, step: Optional[int], device: str, dtype: Optional[Any] = None):
    """读适配器权重 ⇒ (模块名, A, B, scale) 列表。**格式由 ckpt 自己说**（不猜键名）。

    `ckpt` 给的是**位置**，两种写法都支持：已经解析好的具体文件（适配器
    `adapter_path(step)` 给的就是这个），或带 `%d` 占位的模板（旧脚本的写法）。
    没有占位就不再格式化它——路径由给它的人负责，这里不猜。

    `step` 只在占位模板里参与取值；具体文件与 step 无关 ⇒ 传 `None`
    （缓存键因此不因 step 分叉，同一文件不会被当成两个 checkpoint 各缓存一份）。

    同一份 ckpt 只读一次（缓存）⇒ 拆成多个槽时不会重复占显存。
    """
    import torch
    dtype = dtype or torch.bfloat16
    key = (ckpt, step, device, str(dtype))
    if key in _LORA_CACHE:
        return _LORA_CACHE[key]
    loc = str(ckpt)
    if "%d" in loc:
        if step is None:
            raise ValueError(
                "ckpt %r 是带 %%d 占位的模板但没给 step：加载哪个 checkpoint 由调用方说，"
                "不默认 0（缺失不折叠，不猜）" % loc)
        path = loc % int(step)
    else:
        path = loc
    d = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    names = list(d["lora_names"])
    store = d.get("lora") or {}
    out = []
    for nm in names:
        A = store[nm + ".A"].to(device, dtype)
        B = store[nm + ".B"].to(device, dtype)
        out.append((nm, A, B, 1.0))
    _LORA_CACHE[key] = (out, d.get("args", {}))
    return _LORA_CACHE[key]


def role_of_module(name: str, manifest: Dict[str, Any]) -> Optional[str]:
    """模块名 ⇒ 它落在哪个角色里（**按角色表判定，不认路径**）。"""
    roles = (manifest or {}).get("roles") or {}
    for r in ("attention-like", "mlp-like", "ssm-like", "moe-expert", "moe-router",
              "norm-like", "embed-like", "lm_head"):
        for rn in roles.get(r, []) or []:
            if name == rn or name.startswith(rn + "."):
                return r
    return None


class LoRAGroupSlot(Slot):
    """**分组适配器槽**：把适配器按角色分组挂上（可只挂注意力侧 / 只挂前馈侧 / 全挂）。

    为什么要分组：联合挂载要能回答「两个挂载物一起挂时，反应是不是各自反应之和」。
    同一份适配器按角色拆成互不重叠的两组，就是两个**独立**的挂载物，
    交互项因此有明确含义（而不是两个数学上等价的副本）。
    """

    kind = "lora"

    def __init__(self, spec: SlotSpec):
        super().__init__(spec)
        self._inj: Optional[DeltaInjector] = None
        self.n_modules = 0
        self.n_loaded = 0

    def attach(self, model, manifest) -> None:
        # 声明校验先于重依赖加载：缺参是声明错误，不该等 torch/量化模块 import 完才报。
        p = self.spec.params
        ckpt = p.get("ckpt")
        if not ckpt:
            # 挂载物不许静默失效：缺 checkpoint 不是「挂上了一个空适配器」，
            # 而是声明不完整——读数是带着这个槽的，静默返回会让干预看起来成功。
            raise ValueError(
                "槽 %r 没有声明 ckpt：适配器槽挂不上去（挂载物不许静默失效）" % self.spec.key)
        step = p.get("step")
        if step is None and "%d" in str(ckpt):
            raise ValueError(
                "槽 %r 的 ckpt 是带 %%d 占位的模板但没声明 step：加载哪个 checkpoint "
                "由调用方说，不默认 0（缺失不折叠，不猜）" % self.spec.key)
        group = p.get("group", "all")           # 角色名或 "all"
        dev = _require_param(p, "device", self.spec.key)   # 硬件是输入，不默认 cuda
        step_arg = int(step) if step is not None else None
        import torch
        first = next(iter(model.parameters()), None)
        dtype = first.dtype if first is not None else None
        items, args = load_lora_factors(ckpt, step_arg, dev, dtype=dtype)
        picked = []
        for nm, A, B, s in items:
            if group != "all" and role_of_module(nm, manifest) != group:
                continue
            picked.append((nm, A, B, s))
        self.n_loaded = len(items)
        self.n_modules = len(picked)
        self._inj = DeltaInjector(model, picked)
        self._inj.attach()
        self.handles = list(self._inj.handles)

    def detach(self) -> None:
        if self._inj is not None:
            self._inj.detach()
            self._inj = None
        super().detach()

    def summary(self) -> dict:
        d = dict(self.spec.to_dict(), attached=bool(self.handles),
                 n_modules=self.n_modules, n_loaded=self.n_loaded,
                 group=self.spec.params.get("group", "all"))
        return d


class QuantizedBaseSlot(Slot):
    """**量化底座槽**：底座本身也是一种挂载物（QLoRA 的另一半）。

    把模型的二维权重就地量化到 4bit NF4，并逐模块记账（相对误差）。
    **不可逆**：摘下槽并不能把权重变回去 ⇒ 记账里写明「本槽是单向的」。
    """

    kind = "quantized_base"

    def __init__(self, spec: SlotSpec):
        super().__init__(spec)
        self.info: Dict[str, Any] = {}

    def attach(self, model, manifest) -> None:
        # 声明校验先于重依赖加载（quant 经 torch）：缺参是声明错误，先报它。
        p = self.spec.params
        block = int(_require_param(p, "block", self.spec.key))
        double_quant = bool(_require_param(p, "double_quant", self.spec.key))
        skip_roles = tuple(_require_param(p, "skip_roles", self.spec.key))
        from . import quant as AQ
        self.info = AQ.quantize_model_(
            model, manifest,
            block=block,
            double_quant=double_quant,
            skip_roles=skip_roles,
            role_bindings=p.get("role_bindings"))
        self.handles = []

    def detach(self) -> None:
        super().detach()

    def summary(self) -> dict:
        d = dict(self.spec.to_dict(), attached=True, irreversible=True,
                 summary=self.info.get("summary", {}), scheme=self.info.get("scheme", {}))
        return d

