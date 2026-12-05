"""atlas_runtime.adapters.ternary_gguf -- 本项目的三值 GGUF 底座（Bonsai2）

**家族特有的东西全部收在这里**：GGUF 解码器、Qwen3_5 的 `causal_conv1d_update` 补丁、
LoRA checkpoint 的读法。以前这些散在 12 个脚本里各抄一遍。

spec：`bonsai2:<step>`（step=0 ⇒ 只加载底座，不挂适配器）
"""
from __future__ import annotations
from atlas_runtime.py_discipline import recognition

import os
from contextlib import nullcontext
from typing import Any, Dict, Optional

from .. import paths
from .base import EXECUTION_READY, Loaded, ModelAdapter, RowSource, execution_declaration
from .registry import artifact_declaration


def _engine_loader():
    """导入 handover 引擎，并把它的路径常量改成解析结果（不改引擎源文件）。"""
    import sys
    engine = paths.engine_dir()
    if str(engine) not in sys.path:
        sys.path.insert(0, str(engine))
    import loader as bonsai_loader  # noqa: E402
    _rebind_engine_paths(bonsai_loader)
    return bonsai_loader


def _rebind_engine_paths(mod) -> None:
    """把 ``M`` / ``GGUF_PATH`` / ``PERM`` 换成 paths 的解析结果。

    ``Decoder.__init__`` 的默认参数在 import 时已经绑定，必须一并重绑，
    否则只改模块常量不会生效。
    """
    gguf = str(paths.gguf_path())
    mod.M = str(paths.models_dir()) + os.sep
    mod.GGUF_PATH = gguf
    mod.PERM = str(paths.perm_dir()) + os.sep
    defaults = list(getattr(mod.Decoder.__init__, "__defaults__", ()) or ())
    if defaults and isinstance(defaults[0], str):
        defaults[0] = gguf
        mod.Decoder.__init__.__defaults__ = tuple(defaults)


def _load_on_device(loader, device):
    """Route unindexed CUDA allocations in the external engine and verify the actual weights."""
    import inspect
    import torch

    target = torch.device(device)
    scope = nullcontext() if target.index is None else torch.cuda.device(target)
    with scope:
        index = torch.cuda.current_device() if target.index is None else target.index
        resolved = torch.device("cuda", index)
        args = {"device": str(resolved)} if "device" in inspect.signature(loader.load_model).parameters else {}
        model, _ = loader.load_model(**args)
        actual = {p.device for p in model.parameters()}
        if actual and actual != {resolved}:
            raise ValueError(f"Bonsai2 loader placed weights on {actual}, requested {resolved}")
        return model


class TernaryGGUFAdapter(ModelAdapter):
    name = "bonsai2"
    kinds = ("bonsai2:",)
    summary = "Bonsai2 三值量化底座（GGUF→HF 解码）+ LoRA 适配器"
    # 家族自己的事实：这一族有 `lora_step<step>.pt` 这样的增量权重（位置见 `adapter_path`）。
    # 上层要判断「这一臂有没有 checkpoint 可挂」时读这个声明，不要看 spec 长相或模型名字。
    has_incremental_checkpoint = True
    execution = execution_declaration(EXECUTION_READY, surface=["forward", "logits", "parameters"])

    def load(self, spec: str, device: str = "cuda", **kw) -> Loaded:
        arg = self.location_of(spec)          # 由唯一的 spec 拆解处给出
        if not str(arg).isdigit():
            raise ValueError("bonsai2 spec 的参数必须是非负整数 step（spec %r ⇒ 解析出 %r）"
                             % (spec, arg))
        step = int(arg)
        import torch
        if torch.device(device).type != "cuda":
            raise ValueError("Bonsai2 原始加载器目前仅支持 cuda 设备；不能将结果标为其他设备")
        # Resolve the checkpoint before loading the large base model.
        if step:
            paths.ckpt_path(step)
        # 底座工件的位置 + 它自己的声明（只读容器索引，不读权重）。
        # 位置在本机解析不出来 ⇒ 把「要什么、该设哪个环境变量、查过哪些地方」记成事实：
        # 不编一个路径，也不把「没有这个工件」说成「有」。底座能不能真的加载由引擎说。
        identity_missing: list = []
        try:
            gguf = str(paths.gguf_path())
        except paths.MissingArtifact as e:
            gguf = ""
            identity_missing.append({"field": "gguf-base-location", "reason": str(e),
                                     "env_var": e.env_var, "looked": list(e.looked)})
            art = {"missing": {"field": "artifact-declaration",
                               "reason": "底座 GGUF 的位置没有解析出来 ⇒ 没有可读的容器"}}
        else:
            art = artifact_declaration(gguf)
        declared = (art.get("declared") or {})
        if "missing" in art:
            identity_missing.append(art["missing"])
        name = declared.get("name") or self.name     # 工件说的 > 适配器自己声明的
        # 模块级补丁要在建模之前装好（和这些脚本原来的顺序一致），
        # 逐模块的 conv1d 补丁只能在拿到模块树之后装；补丁结果由 patch() 记账。
        self._impl_patch()
        bonsai_loader = _engine_loader()
        model = _load_on_device(bonsai_loader, device)
        patched = self.patch(model)
        mounted = mount_lora(model, step, device=device)
        if mounted is not None:
            # Retain handles for the lifetime of the loaded model.
            model._atlas_lora_mount = mounted
        from ..declaration import declare
        man = declare(model, name=name, extra={"spec": spec, "device": device,
                                               "adapter": self.name, "step": step,
                                               "patched": patched, "uri": gguf,
                                               "artifact_declared": declared,
                                               "identity_missing": identity_missing})
        man["execution"] = self.execution_for_load(device=device)
        attachment = self.attachment(model, man, **kw)
        return Loaded(model=model, manifest=man,
                      meta={"name": name, "spec": spec, "device": device,
                            "step": step, "patched": patched, "uri": gguf,
                            "artifact_declared": declared,
                            "identity_missing": identity_missing},
                      roles=man.get("roles") or {}, row_source=self.row_source(),
                      attachment=attachment)

    # ---- 家族特有补丁（以前散在每个脚本里）----
    def _impl_patch(self) -> str:
        """把这一族的 HF 实现切到 torch 路径（模块级，必须在建模之前装好）。

        返回空串 = 装上了；否则返回模块自己的说法（家族不认识 ⇒ 不硬试，也不谎报）。
        命令入口不再各自 import 这个家族模块。
        """
        try:
            from transformers.models.qwen3_5 import modeling_qwen3_5 as impl
            impl.chunk_gated_delta_rule = impl.torch_chunk_gated_delta_rule
        except Exception as e:
            return str(e)[:120]
        return ""

    def patch(self, model) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        err = self._impl_patch()
        out["chunk_gated_delta_rule"] = "torch" if not err else "skipped: %s" % err
        try:
            from transformers.models.qwen3_5 import modeling_qwen3_5 as impl
            n = 0
            for m in model.modules():
                f = getattr(m, recognition("conv_update_fn"), None)
                if f is not None and getattr(f, "__module__", "") != impl.__name__:
                    m.causal_conv1d_update = impl.torch_causal_conv1d_update
                    n += 1
            if n:
                out["causal_conv1d_update"] = n
        except Exception as e:                      # 家族不认识 ⇒ 不用补丁，不报错
            out["causal_conv1d_update_skipped"] = str(e)[:120]
        # torch 必须在 try 之外 import：它在 except Exception 里，
        # NameError 会被一起吞掉 ⇒ 闪退优化静默失效（不报错，但没生效）。
        import torch
        try:
            torch.backends.cuda.enable_flash_sdp(False)
            out["flash_sdp"] = "disabled"
        except Exception as e:                      # 装不上就说装不上，不静默
            out["flash_sdp_disable_failed"] = str(e)[:120]
        return out

    # ---- 评测行 ----
    def row_source(self) -> Optional[RowSource]:
        rows = paths.rows_path()
        if rows is None:                     # 本机没有行集 ⇒ 模型可加载，行不可用
            return None
        try:
            tok = str(paths.tokenizer_dir())
        except paths.MissingArtifact:
            tok = ""
        tmpl = paths.template_path()
        return RowSource(rows_path=str(rows),
                         template_path=str(tmpl) if tmpl else "",
                         tokenizer_path=tok, rowset="pool_compliant")

    # ---- 适配器 checkpoint ----
    @staticmethod
    def adapter_path(step: int) -> str:
        return str(paths.ckpt_path(step))


class MountedLoRA:
    """挂在模块上的 LoRA（``delta = (x Aᵀ) Bᵀ``），与 engine 同一读法。"""

    def __init__(self, model, step: int, device: str = "cuda") -> None:
        import torch

        payload = torch.load(str(paths.ckpt_path(step)), map_location="cpu",
                             weights_only=True, mmap=True)
        self.names = list(payload["lora_names"])
        self.rank = int(payload["args"]["rank"])
        modules = dict(model.named_modules())
        self.hooks = []
        try:
            for name in self.names:
                a = payload["lora"][name + ".A"].to(device, torch.bfloat16)
                b = payload["lora"][name + ".B"].to(device, torch.bfloat16)
                self.hooks.append(modules[name].register_forward_hook(
                    lambda mod, inp, out, a=a, b=b: out + ((inp[0] @ a.T) @ b.T)))
        except Exception:
            self.remove()
            raise
        del payload

    def remove(self) -> None:
        for handle in self.hooks:
            handle.remove()
        self.hooks = []


def mount_lora(model, step: int, device: str = "cuda") -> Optional[MountedLoRA]:
    """挂 ``step`` 的 LoRA；``step <= 0`` 返回 None（底座态）。"""
    if step <= 0:
        return None
    return MountedLoRA(model, step, device)
