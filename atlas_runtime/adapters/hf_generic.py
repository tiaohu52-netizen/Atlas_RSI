"""atlas_runtime.adapters.hf_generic -- **任意 HF 家族**（换模型的主力路径）

这一层是「换一个模型也能用」的关键：它不认家族名，只做三件事：
  1. 按检查点声明的模型类装载（或从 config 造一个小的）
  2. 交给**声明层**（`declaration.declare`）去认角色 —— 认角色的逻辑本来就是结构驱动的
  3. 把角色表交给探针

支持的 spec：
  * `hf:<本地路径或hf id>`         —— Transformers 可装载的模型
  * `hfcfg:<family>`               —— 用该家族的**真实 HF 类**造一个极小的模型（跨家族回归用）
  * `hfcfg:<family>:<layers>:<hidden>:<heads>` —— 指定规模
"""
from __future__ import annotations
from .. import data_tables

import os
from typing import Any, Dict, Optional


from ..declaration import declare
from .base import (EXECUTION_READY, IngestRefusal, Loaded, MissingEdge, MissingInput,
                   ModelAdapter, NeedsBackend, RowSource, UndeterminedArtifact,
                   execution_declaration, hf_artifact_claim)

# 跨家族回归用的极小配置（**用真实 HF 类**，不是手写玩具）
_TINY = data_tables.ref("protocol_tables", "hf_generic._tiny", kind="dict")


def _checkpoint_loader(config, directory):
    import transformers
    from transformers import AutoModel, PreTrainedModel

    declared = getattr(config, "architectures", None) or ()
    auto_map = {k: v for k, v in (getattr(config, "auto_map", None) or {}).items()
                if k.startswith("AutoModel") and isinstance(v, str)}
    for name in declared:
        for key, target in auto_map.items():
            if target.rsplit(".", 1)[-1] == name and hasattr(transformers, key):
                return getattr(transformers, key), False
        cls = getattr(transformers, name, None)
        if isinstance(cls, type) and issubclass(cls, PreTrainedModel):
            return cls, False
    if len(set(auto_map.values())) == 1:
        for key in auto_map:
            if hasattr(transformers, key):
                return getattr(transformers, key), False
    if declared or auto_map:
        raise NotImplementedError(f"needs_backend: resolve the checkpoint architecture {declared} with auto_map {auto_map}")
    from .hf_checkpoint import class_from_weights
    return class_from_weights(config, directory) or AutoModel, True


def _missing_module(exc: BaseException) -> str:
    """从第三方 ImportError 里认出**缺哪个模块**（认不出就说「可选依赖」，不猜）。"""
    name = getattr(exc, "name", None)
    if isinstance(name, str) and name:
        return name
    text = str(exc)
    marker = "No module named "
    index = text.find(marker)
    if index >= 0:
        tail = text[index + len(marker):]
        quote = tail.find("'")
        if quote >= 0:
            end = tail.find("'", quote + 1)
            if end > quote:
                return tail[quote + 1:end]
    marker = "pip install '"
    index = text.find(marker)
    if index >= 0:
        tail = text[index + len(marker):]
        end = tail.find("'")
        if end > 0:
            return tail[:end].split(">=")[0].split("==")[0].split("<")[0].strip()
    return "optional-dependency"


def _tied_aliases(state_dict: Dict[str, Any]) -> set:
    """共享同一个张量的那些参数名（tied weights 的别名）——它们缺一个不算缺。"""
    groups: Dict[int, List[str]] = {}
    for name, tensor in state_dict.items():
        groups.setdefault(id(tensor), []).append(name)
    aliases = set()
    for names in groups.values():
        if len(names) > 1:
            aliases.update(names)
    return aliases

class HFGenericAdapter(ModelAdapter):
    name = "hf"
    #: 本适配器**自己声明**它认的写法；拆解由 base.ModelAdapter.claims 统一做一次
    kinds = ("hf:", "hfcfg:")
    summary = "按检查点声明装载 HF 模型，也可用真实家族类构造小模型"
    execution = execution_declaration(EXECUTION_READY, surface=["forward", "logits", "parameters"])
    #: 按家族类现造极小模型的写法（location = 家族名[:层:宽:头]）——造，不读权重。
    #: scheme 只在本适配器自己声明的 kinds 里写一次，不另立常量。
    BUILT_SCHEMES = kinds[1:]
    #: 本适配器的**主写法**（= ``kinds[0]``）：报缺工件时指明是哪个 spec。
    #: 同样取自己声明的 kinds，不另写一份前缀字面量。
    SCHEME = kinds[0]

    def claims_artifact(self, location: str) -> bool:
        """裸路径也认：**问 transformers 能不能在这个位置读到模型声明**（不认名字）。"""
        return hf_artifact_claim(location)

    def _is_cfg_scheme(self, scheme: str) -> bool:
        """命中的写法是否属于「按家族类现造」那一支（本适配器自己声明的集合）。"""
        return scheme in self.BUILT_SCHEMES

    # ---- 装载 ----
    def load(self, spec: str, device: str = "cpu", **kw) -> Loaded:
        from transformers import AutoConfig, PreTrainedModel
        from ..hf_quant import detect_4bit
        s = str(spec)
        scheme, location = self.claims(s) or ("", s)
        # 通用性口径：hf 工件目录自带 custom code（configuration_*.py / modeling_*.py）
        # 是常态而不是例外；本地工件默认信任并只读本地，调用方仍可显式覆盖。
        # 没有这个默认，session.load 的所有 op（generate/measure/…）对 custom-code
        # 模型都会在装载层失败——不是模型的问题，是入口少了一个默认值。
        if kw.get("trust_remote_code") is None:
            kw["trust_remote_code"] = True
        if kw.get("local_files_only") is None and os.path.isdir(location):
            kw["local_files_only"] = True
        profile = os.path.join(location, ".atlas-loop-execution.json")
        quantization = os.path.join(location, ".atlas-quantization.json")
        has_profile = not self._is_cfg_scheme(scheme) and os.path.isfile(profile)
        has_quantization = not self._is_cfg_scheme(scheme) and os.path.isfile(quantization)
        precision = None
        if not self._is_cfg_scheme(scheme) and kw.get("torch_dtype") is None and kw.get("dtype") is None:
            kw["dtype"] = "auto"
        if self._is_cfg_scheme(scheme):
            model, cfg_name = self._build_tiny(location)
        else:
            path = location
            self._require_weights(path)
            config = kw.get("config")
            if config is None or isinstance(config, (str, os.PathLike)):
                config_args = {k: kw[k] for k in ("subfolder", "revision", "trust_remote_code", "local_files_only",
                                                    "token", "cache_dir", "force_download") if k in kw}
                config = AutoConfig.from_pretrained(config or path, **config_args)
            loader, inferred = _checkpoint_loader(config, os.path.join(path, kw.get("subfolder") or ""))
            load_options = dict(kw, config=config)
            if issubclass(loader, PreTrainedModel):
                load_options.pop("trust_remote_code", None)
            quant = detect_4bit(config)
            if quant is not None:
                model, cfg_name = self._load_native_4bit(path, config, loader, quant)
            elif inferred:
                load_options["output_loading_info"] = True
                model, info = self._from_pretrained(loader, path, load_options)
                incomplete = {k: v for k, v in info.items() if v and k in
                              ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs", "conversion_errors")}
                if incomplete:
                    raise NotImplementedError(f"needs_backend: inferred checkpoint class does not load exactly: {incomplete}")
            else:
                model = self._from_pretrained(loader, path, load_options)
            if (quant is None
                    and all(kw.get(key) in (None, "auto") for key in ("dtype", "torch_dtype"))
                    and kw.get("state_dict") is None and kw.get("use_safetensors") is not False
                    and not kw.get("quantization_config")):
                from .checkpoint_precision import preserve_local_precision
                precision = preserve_local_precision(model, os.path.join(path, kw.get("subfolder") or ""),
                                                     variant=kw.get("variant"))
            cfg_name = type(model.config).__name__
        model = model.to(device).eval()
        patched = self.patch(model)
        man = declare(model, name=self._declared_name(scheme, location), extra={
            "spec": s, "device": device, "adapter": self.name, "hf_config": cfg_name,
            "patched": patched,
            "load_kwargs": {k: str(v) for k, v in sorted(kw.items())}})
        man["execution"] = self.execution_for_load(device=device)
        if precision is not None:
            man["checkpoint_precision"] = precision
        attachment = self.attachment(model, man)
        loaded = Loaded(model=model, manifest=man,
                      meta={"name": man.get("name", s), "spec": s, "device": device,
                            "hf_config": cfg_name, "patched": patched,
                            "revision": getattr(model.config, "_commit_hash", None) or kw.get("revision")},
                      roles=man.get("roles") or {},
                      row_source=self.row_source_for(scheme, location),
                      attachment=attachment)
        parent_digest = None
        if has_quantization:
            from ..loop_quant_mount import mount_from_declaration, read_declaration
            from ..model_identity import state_sha256

            parent_digest = state_sha256(model, 4 * 1024 * 1024)
            try:
                declaration = read_declaration(location)
            except (OSError, ValueError) as exc:
                receipt = dict(status="skipped", modules=0, verified_tensors=0, reason=str(exc))
            else:
                receipt = mount_from_declaration(loaded, declaration, location, device, parent_digest=parent_digest)
            loaded.meta["quantization"] = loaded.manifest["quantization"] = receipt
        if has_profile:
            from ..loop_kernel import activate_profile
            activate_profile(loaded, profile, device, parent_digest=parent_digest)
            if has_quantization:
                loaded.meta["loop_execution"]["quantization"] = loaded.meta["quantization"]
            loaded.manifest["loop_execution"] = loaded.meta["loop_execution"]
        if type(self) is HFGenericAdapter and not (patched or has_profile or has_quantization):
            from ..forward_cache_providers import bind_bundled

            loaded.forward_cache_providers = bind_bundled(loaded, device=device)
        return loaded


    # ---- 拒绝理由 / 类型化状态 ------------------------------------------------
    def artifact_refusal(self, location: str) -> str:
        """裸位置为什么没被 HF 认领（**工件事实**，不是猜）。"""
        from .base import hf_artifact_claim_detail
        claimed, reason = hf_artifact_claim_detail(location)
        if claimed:
            return ""
        return reason

    @staticmethod
    def _require_weights(path: str) -> None:
        """工件**没有权重文件** ⇒ 立刻报 missing（**先于任何依赖检查**）。

        判据是**按容器字节读工件**（不是文件名 / 后缀）：目录里读不出张量清单
        ⇒ 就是没有权重。缺权重比缺依赖更根本，所以这一步排在依赖检查前面。
        """
        from .. import weight_inference
        if not os.path.exists(str(path)):
            return                 # 本机没这个路径 ⇒ 可能是 hub id，交给 transformers
        try:
            weight_inference.read_tensor_index(path)
        except weight_inference.UnsupportedContainer as exc:
            raise MissingInput(
                "工件 %s 里没有可读的权重文件：%s" % (path, exc),
                edges=[MissingEdge("weight-file", str(path), "按容器字节读不出张量清单")],
                where=HFGenericAdapter.SCHEME + str(path),
                hint="把权重文件放进这个目录（或指向正确的路径）；Atlas 不用随机权重兜底，"
                     "也不先报依赖缺失——缺权重比缺依赖更根本。")
        except OSError as exc:
            raise MissingInput(
                "工件 %s 读不出权重：%s" % (path, exc),
                edges=[MissingEdge("weight-file", str(path), "容器读不出来")],
                where=HFGenericAdapter.SCHEME + str(path),
                hint="检查权重文件是否完整（分片是否齐）。")

    @staticmethod
    def _from_pretrained(loader, path, load_options):
        """调 transformers 的装载口；**第三方异常不原样当 Atlas 的状态交出去**。"""
        try:
            return loader.from_pretrained(path, **load_options)
        except ImportError as exc:
            module = _missing_module(exc)
            raise NeedsBackend(
                "装载 %s 需要本机没有的后端：%s: %s" % (path, type(exc).__name__, exc),
                edges=[MissingEdge("backend:%s" % module, str(path),
                                   "第三方装载路径要的依赖本机没有")],
                where=HFGenericAdapter.SCHEME + str(path),
                hint="装上该依赖，或改走 Atlas 的原生路径（4-bit 权重走 atlas_runtime.hf_quant）",
                detail={"third_party_type": type(exc).__name__,
                        "third_party_message": str(exc)}) from exc

    def _load_native_4bit(self, path: str, config, loader, quant: Dict[str, Any]):
        """HF 4-bit 权重：**Atlas 自己解**（不装 bitsandbytes / accelerate）。

        走不通的那一步（不支持的量化类型 / 读不出 quant_state / 没有具体模型类）
        ⇒ 类型化的 needs_backend / undetermined，缺口写清——不装包、不猜、
        不折成别的状态。
        """
        import copy
        from transformers import PreTrainedModel
        from .. import hf_quant
        if not (isinstance(loader, type) and issubclass(loader, PreTrainedModel)):
            raise NeedsBackend(
                "4-bit 工件 %s 的模型类定不下来（config 里没有可用的 architectures）" % path,
                edges=[MissingEdge("backend:transformers-class", str(path),
                                   "config 没有声明具体模型类")],
                where=self.SCHEME + str(path),
                hint="config.json 里补 architectures，或让 Atlas 能按张量名推断架构。")
        plain = copy.deepcopy(config)
        plain.quantization_config = None
        try:
            model = loader(plain)
            tie = getattr(model, "tie_weights", None)
            if callable(tie):
                tie()
        except Exception as exc:
            raise UndeterminedArtifact(
                "按 config 造稠密模型失败：%s: %s" % (type(exc).__name__, exc),
                edges=[MissingEdge("model-class", str(path), "模型类实例化不了")],
                where=self.SCHEME + str(path),
                hint="这一族需要远程自定义代码或本机不存在的依赖。") from exc
        state_dict = model.state_dict(keep_vars=True)
        shapes = {name: tuple(int(v) for v in tensor.shape)
                  for name, tensor in state_dict.items()}
        try:
            decoded = hf_quant.decode_checkpoint(path, quant, shapes)
        except IngestRefusal:
            raise
        except Exception as exc:
            raise UndeterminedArtifact(
                "解 4-bit 权重失败：%s: %s" % (type(exc).__name__, exc),
                edges=[MissingEdge("4bit-decode", str(path), "解码这一步没走通")],
                where=self.SCHEME + str(path)) from exc
        missing, unexpected = model.load_state_dict(decoded["tensors"], strict=False)
        aliases = _tied_aliases(state_dict)
        real_missing = [name for name in missing if name not in aliases]
        real_unexpected = [name for name in unexpected if name not in aliases]
        if real_missing:
            raise MissingInput(
                "4-bit 工件 %s 缺这些权重：%s" % (path, sorted(real_missing)),
                edges=[MissingEdge("weight-file", str(path), "模型要的权重工件里没有")],
                where=self.SCHEME + str(path),
                hint="补齐缺失的权重文件。")
        if real_unexpected:
            raise UndeterminedArtifact(
                "4-bit 工件 %s 里有模型不认的张量：%s" % (path, sorted(real_unexpected)),
                edges=[MissingEdge("4bit-shape", str(path), "工件与模型的结构对不上")],
                where=self.SCHEME + str(path),
                hint="检查该工件的架构与 config 是否一致。")
        model = model.eval()
        return model, type(model.config).__name__
    def row_source_for(self, scheme: str, location: str) -> Optional[RowSource]:
        """装载之后，**tokenizer / 行集从哪来**（只看解析出来的位置，不看 spec 长相）。

        * 真实权重 + 位置是目录 ⇒ HF 自己的保存约定把 tokenizer 放在同一目录里；
        * 「按家族类现造」的极小夹具既没有行集也没有 tokenizer ⇒ ``None``，
          上层按「缺数据」记账，不假装有一个。
        """
        if not self._is_cfg_scheme(scheme) and os.path.isdir(str(location)):
            return RowSource(tokenizer_path=str(location))
        return None

    @staticmethod
    def _declared_name(scheme: str, location: str) -> str:
        """声明里的名字来自**解析出的位置**（工件目录名 / 家族名），不是 spec 全文。

        位置没有 basename（如 hub id 里的 ``/`` 结尾、或空串）时退回写法名本身，
        名字仍然有出处；**不编造模型名**。
        """
        base = os.path.basename(str(location).rstrip(os.sep))
        return base or str(location) or scheme.rstrip(":") or scheme

    # ---- 极小模型（跨家族回归）----
    @staticmethod
    def _build_tiny(arg: str):
        import transformers
        from transformers import AutoConfig, AutoModelForCausalLM
        parts = arg.split(":")
        family = parts[0]
        spec = _TINY.get(family)
        if spec is None:
            raise UndeterminedArtifact(
                "没有这个家族的极小配置：%r（现有: %s）" % (family, ", ".join(_TINY)),
                edges=[MissingEdge("family-config", str(family), "极小配置表里没有这一族")])
        cfg_name = spec["config"]
        n_layers = int(parts[1]) if len(parts) > 1 else 2
        hidden = int(parts[2]) if len(parts) > 2 else 32
        heads = int(parts[3]) if len(parts) > 3 else 4
        cfg_cls = getattr(transformers, cfg_name)
        kw = dict(hidden_size=hidden, num_hidden_layers=n_layers, num_attention_heads=heads,
                  intermediate_size=hidden * 2, vocab_size=64)
        if spec["kv_heads"]:
            kw["num_key_value_heads"] = max(1, heads // 2)
        cfg = cfg_cls(**kw)
        model = AutoModelForCausalLM.from_config(cfg)
        return model, cfg_name

    def row_source(self) -> Optional[RowSource]:
        return None
