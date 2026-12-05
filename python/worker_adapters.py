"""挂载物：LoRA step、外部 PEFT 适配器与量化底座。"""

from __future__ import annotations
import os
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# 挂载物（adapter）
# ---------------------------------------------------------------------------
def _lora_ckpt_location(loaded: Any, step: int, spec: str) -> str:
    """这一步增量权重放在哪儿：**环境变量是显式覆盖**，否则问认领这个模型的家族
    （`has_incremental_checkpoint` / `adapter_path` 是适配器自己声明的事实）。
    两处都给不出 ⇒ 说清楚缺哪一个，不编一个默认路径。
    """
    ckpt = os.environ.get("ATLAS_LORA_CKPT")
    if ckpt:
        return ckpt
    from atlas_runtime import adapters as AD

    name = str((loaded.meta or {}).get("adapter") or "")
    if not name:
        raise ValueError("adapter 字段 %r 要挂增量权重，但装载结果里没有出处说明这是哪一族"
                         "（loaded.meta 无 adapter）⇒ 设 ATLAS_LORA_CKPT=<ckpt 路径>" % spec)
    ad = AD.get(name)
    if not ad.has_incremental_checkpoint:
        raise ValueError("适配器 %s 声明它没有可挂载的增量权重 ⇒ adapter 字段 %r 挂不上"
                         % (name, spec))
    return ad.adapter_path(step)

def mount_adapter(loaded: Any, spec: str, device: str) -> None:
    """按协议 §1.1 的 ``adapter`` 字段挂上东西（LoRA step / 量化底座）。

    这个字段有**它自己的语法** ``<kind>[:参数][@角色]``（它不是模型 spec，spec 的
    拆解只在注册表里做一次）。kind 之外的参数不给就明说缺哪一项 —— 不替请求编事实。

    **为什么复用运行时自己的槽机制**：挂载是「模型之外、但影响模型的东西」，
    运行时已经有槽（atlas_runtime.slots）声明了挂哪、怎么生效、谁能测到；
    自己另写一套挂载会让同一个东西在两处有不同定义。
    """
    from atlas_runtime import slots as SL

    text = spec.strip()
    if not text:
        return
    body, _, role = text.partition("@")           # 角色写在最后：…@<role>
    kind, has_param, param = body.partition(":")  # 参数写在冒号后：kind:<param>
    role = role or "all"

    def _mount(slot_spec: Any, build) -> None:
        registry = SL.SlotRegistry()
        registry.register(slot_spec)
        # 注册表按 slot 自己声明的 kind 找 builder；不注册就会报「槽类型没有 builder」
        # ——那是配置漏了，不是模型的问题。
        registry.register_builder(slot_spec.kind, build)
        registry.load(slot_spec.key, loaded.model, loaded.manifest)
        loaded.meta["slots"] = registry.manifest()

    if kind == SL.LoRAGroupSlot.kind:
        if not has_param or not param.strip():
            raise ValueError("adapter 字段 %r 缺步数：写 lora:<step>[@角色]"
                             "（挂哪一步由请求说，这里不默认某一步）" % spec)
        step = int(param.strip())
        slot_spec = SL.SlotSpec(
            key="%s.%d" % (SL.LoRAGroupSlot.kind, step), kind=SL.LoRAGroupSlot.kind,
            attach={"role": role}, effect="forward", applies_at="both",
            visible=[], metric={"estimator": "atlas_runtime.slots.LoRAGroupSlot",
                                "quantity": "||ΔW x||/||W x||"},
            params={"ckpt": _lora_ckpt_location(loaded, step, spec), "step": step,
                    "group": role, "device": device},
            note="协议 adapter 字段：lora[:step][@role]")
        _mount(slot_spec, lambda sp: SL.LoRAGroupSlot(sp))
        return
    # peft:<adapter目录>[@角色] —— 外部 PEFT 适配器目录（如 LlamaFactory saves/*）。
    # 这是生态事实标准；挂载即挂上，不 merge（权重是否烘焙由调用方另说），
    # 挂载事实写进 meta.slots，可被后续读数引用。
    if kind == "peft":
        if not has_param or not param.strip():
            raise ValueError("adapter 字段 %r 缺路径：写 peft:<adapter目录>[@角色]" % spec)
        import os as _os
        path = param.strip()
        if not _os.path.isdir(path):
            raise ValueError("peft 适配器目录不存在：%r" % path)
        from peft import PeftModel
        loaded.model = PeftModel.from_pretrained(loaded.model, path)
        loaded.model.eval()
        loaded.meta.setdefault("slots", {})["peft"] = {"path": path, "role": role or "all"}
        return
    # 协议里量化底座写作 quantized:<bits>（简写 quant:<bits>）；
    # 槽层对它的声明是 QuantizedBaseSlot.kind，slot_spec 用那个名字。
    if kind in ("quantized", "quant"):
        if not has_param or not param.strip():
            raise ValueError("adapter 字段 %r 缺位宽：写 quantized:<bits>（这里不默认某个位宽）" % spec)
        bits = int(param.strip())
        if bits != 4:
            # 运行时的量化底座槽只实现了 4bit NF4（atlas_runtime.quant）；
            # 别的位宽它会**默默按 4bit 做** ⇒ 这里直接说清楚，不让请求假装生效。
            raise ValueError(
                "量化底座只实现了 4bit NF4（收到 %d bit）；要别的位宽得先改 atlas_runtime.quant" % bits
            )
        from atlas_runtime import quant as AQ
        slot_spec = SL.SlotSpec(
            key="%s.%d" % (SL.QuantizedBaseSlot.kind, bits), kind=SL.QuantizedBaseSlot.kind,
            attach={"role": "all"}, effect="forward", applies_at="both",
            visible=[], metric={"estimator": "atlas_runtime.slots.QuantizedBaseSlot",
                                "quantity": "weight relative error"},
            params={"bits": bits, "device": device,
                    "block": AQ.DEFAULT_BLOCK,
                    "double_quant": AQ.DEFAULT_DOUBLE_QUANT,
                    "skip_roles": list(AQ.DEFAULT_SKIP_ROLES)},
            note="协议 adapter 字段：quantized:<bits>")
        _mount(slot_spec, lambda sp: SL.QuantizedBaseSlot(sp))
        return
    raise ValueError(
        "认不出挂载物 %r（kind=%r）；协议支持的写法：lora[:step][@role]、quantized:<bits>，"
        "对应槽层声明的 kind %s" % (spec, kind, ", ".join(
            sorted({SL.LoRAGroupSlot.kind, SL.QuantizedBaseSlot.kind}))))
