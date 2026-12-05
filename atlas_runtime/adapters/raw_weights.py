"""atlas_runtime.adapters.raw_weights -- **只有数字的权重**（看张量名与形状装载）。

缺口（本次实测）：`atlas_runtime/weights.py` 的 `container_kind()` 只按**容器字节**
判型，返回 `"gguf"` / `"safetensors"` / `""`。裸权重文件（单个 `.safetensors` 没有
`config.json`、torch `.pt`/`.bin`、numpy `.npy`/`.npz`）因此**没有任何适配器
认领** ⇒ 注册表给 `no_adapter`；`hf_generic` 的 `claims_artifact` 问的是
「transformers 能否在这个位置读到**模型声明**」，没有 config 就认领不了。

本适配器补上这一段：

  * **认领**（`claims_artifact`）：判据是**工件自身可验证的事实**——
    「按容器字节能读出张量清单」且「清单里有解码层堆」。文件名/后缀**不作为证据**。
  * **推断**：`atlas_runtime.weight_inference` 从**张量名与形状**把架构读出来
    （层数 / hidden / 头数与头维 / 词表 / FFN 宽度 / 归一化种类与位置 / MoE /
    tied embedding），每条事实带出处。
  * **前向**：装出来的是**真能前向**的 torch `nn.Module`（参数可枚举、参数可编辑），
    `forward(input_ids, past_key_values=..., use_cache=..., attention_mask=...)`
    返回 token 级 logits 与 `past_key_values`；带 `vocab_size` 的 config 与
    `can_generate()`（live 会话的前向契约）。
  * **拒绝**：推断不出 ⇒ **结构化拒绝**（`RawWeightsUnsupported`，消息以
    `needs_backend:` 开头），写清**缺哪条事实**——不猜、不用随机权重兜底、
    不回落成恒等映射。

工件自己没说、但**权重里也不可能携带**的标量（RoPE 基准、归一化 ε）有两个来源：
同目录的 `config.json`（工件自己的声明），或 transformers 通行的**约定默认**
（用了就在清单里标成 `convention-default`，绝不冒充成工件的事实）。
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from .. import weight_inference
from ..declaration import declare
from .base import EXECUTION_READY, Loaded, ModelAdapter, RowSource, execution_declaration


class RawWeightsUnsupported(NotImplementedError):
    """**结构化拒绝**：推断不出架构事实 ⇒ 显式失败（不猜、不兜底、不崩）。

    `missing` 是**缺哪条事实**的清单（每条有 `fact` 与 `reason`）。消息以
    `needs_backend:` 开头（Atlas 的既有约定：这条缺口要补声明或换后端才能补）。
    """

    def __init__(self, missing: Any, reason: str = ""):
        self.missing = [dict(item) for item in (missing or [])]
        detail = reason or "；".join(
            "%s（%s）" % (item.get("fact", "?"), item.get("reason", ""))
            for item in self.missing)
        super().__init__("needs_backend: %s" % detail)


# --------------------------------------------------------------------- torch 模型
#: torch 模型类**按需构造**（导入期不碰 torch：重依赖只在真要用时装）。
_CLASSES: Dict[str, Any] = {}


def _torch_classes() -> Dict[str, Any]:
    """构造（或取回）本适配器的 torch 模块类。"""
    if _CLASSES:
        return _CLASSES
    import torch
    from torch import nn
    from torch.nn import functional as F

    def _rotate_half(x):
        half = x.shape[-1] // 2
        return torch.cat((-x[..., half:], x[..., :half]), dim=-1)

    def _repeat_kv(x, n_rep):
        if n_rep == 1:
            return x
        batch, heads, seq, dim = x.shape
        return (x[:, :, None, :, :].expand(batch, heads, n_rep, seq, dim)
                .reshape(batch, heads * n_rep, seq, dim))

    class RawNorm(nn.Module):
        """归一化（`rmsnorm` / `layernorm`）。**方差在 float32 里算**（与 HF 同语义）。"""

        def __init__(self, hidden_size, eps, kind="rmsnorm"):
            super().__init__()
            self.kind = str(kind)
            self.variance_epsilon = float(eps)
            self.weight = nn.Parameter(torch.ones(hidden_size))
            self.bias = (nn.Parameter(torch.zeros(hidden_size))
                         if self.kind == "layernorm" else None)

        def forward(self, x):
            if self.kind == "layernorm":
                return F.layer_norm(x, (x.shape[-1],), self.weight, self.bias,
                                    self.variance_epsilon)
            dtype = x.dtype
            x32 = x.to(torch.float32)
            variance = x32.pow(2).mean(-1, keepdim=True)
            out = x32 * torch.rsqrt(variance + self.variance_epsilon)
            return self.weight * out.to(dtype)

        def extra_repr(self):
            return "kind=%s, eps=%g" % (self.kind, self.variance_epsilon)

    class RawAttention(nn.Module):
        """因果注意力：q/k/v/o 四件套 +（可选）头维归一化 + GQA 重复。"""

        def __init__(self, arch, layer_idx):
            super().__init__()
            self.layer_idx = int(layer_idx)
            self.num_heads = int(arch.num_attention_heads)
            self.num_kv_heads = int(arch.num_key_value_heads)
            self.head_dim = int(arch.head_dim)
            self.n_rep = self.num_heads // self.num_kv_heads
            self.scaling = self.head_dim ** -0.5
            self.q_proj = nn.Linear(arch.hidden_size, self.num_heads * self.head_dim,
                                     bias=arch.attention_bias)
            self.k_proj = nn.Linear(arch.hidden_size, self.num_kv_heads * self.head_dim,
                                     bias=arch.attention_bias)
            self.v_proj = nn.Linear(arch.hidden_size, self.num_kv_heads * self.head_dim,
                                     bias=arch.attention_bias)
            self.o_proj = nn.Linear(self.num_heads * self.head_dim, arch.hidden_size,
                                     bias=arch.attention_bias)
            if arch.qk_norm:
                self.q_norm = RawNorm(self.head_dim, arch.norm_eps, "rmsnorm")
                self.k_norm = RawNorm(self.head_dim, arch.norm_eps, "rmsnorm")

        def forward(self, hidden_states, position_embeddings, attention_mask,
                    past_key_value=None, use_cache=True):
            bsz, q_len = int(hidden_states.shape[0]), int(hidden_states.shape[1])
            q = self.q_proj(hidden_states).view(
                bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
            k = self.k_proj(hidden_states).view(
                bsz, q_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(hidden_states).view(
                bsz, q_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
            if getattr(self, "q_norm", None) is not None:
                q = self.q_norm(q)
                k = self.k_norm(k)
            cos, sin = position_embeddings
            q = q * cos + _rotate_half(q) * sin
            k = k * cos + _rotate_half(k) * sin
            present = None
            if past_key_value is not None:
                k = torch.cat([past_key_value[0], k], dim=2)
                v = torch.cat([past_key_value[1], v], dim=2)
            if use_cache:
                present = (k, v)
            k = _repeat_kv(k, self.n_rep)
            v = _repeat_kv(v, self.n_rep)
            scores = torch.matmul(q, k.transpose(2, 3)) * self.scaling
            if attention_mask is not None:
                scores = scores + attention_mask
            weights = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
            out = torch.matmul(weights, v)
            out = out.transpose(1, 2).reshape(bsz, q_len, self.num_heads * self.head_dim)
            return self.o_proj(out), present

    class RawMLP(nn.Module):
        """门控前馈（`silu(gate(x)) * up(x)` ⇒ down）。"""

        def __init__(self, arch):
            super().__init__()
            self.gate_proj = nn.Linear(arch.hidden_size, arch.intermediate_size,
                                        bias=arch.mlp_bias)
            self.up_proj = nn.Linear(arch.hidden_size, arch.intermediate_size,
                                      bias=arch.mlp_bias)
            self.down_proj = nn.Linear(arch.intermediate_size, arch.hidden_size,
                                        bias=arch.mlp_bias)

        def forward(self, x):
            return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

    class RawDecoderLayer(nn.Module):
        """一层解码器（归一化位置：`pre` = 子层之前，`post` = 子层之后）。"""

        def __init__(self, arch, layer_idx):
            super().__init__()
            self.norm_placement = str(arch.norm_placement)
            self.self_attn = RawAttention(arch, layer_idx)
            self.mlp = RawMLP(arch)
            if self.norm_placement == "post":
                self.ln_1 = RawNorm(arch.hidden_size, arch.norm_eps, arch.norm_kind)
                self.ln_2 = RawNorm(arch.hidden_size, arch.norm_eps, arch.norm_kind)
            else:
                self.input_layernorm = RawNorm(arch.hidden_size, arch.norm_eps,
                                               arch.norm_kind)
                self.post_attention_layernorm = RawNorm(arch.hidden_size, arch.norm_eps,
                                                        arch.norm_kind)

        def forward(self, hidden_states, position_embeddings, attention_mask,
                    past_key_value=None, use_cache=True):
            if self.norm_placement == "post":
                attn_out, present = self.self_attn(
                    hidden_states, position_embeddings, attention_mask,
                    past_key_value, use_cache)
                hidden_states = self.ln_1(hidden_states + attn_out)
                hidden_states = self.ln_2(hidden_states + self.mlp(hidden_states))
            else:
                normed = self.input_layernorm(hidden_states)
                attn_out, present = self.self_attn(
                    normed, position_embeddings, attention_mask, past_key_value, use_cache)
                hidden_states = hidden_states + attn_out
                hidden_states = hidden_states + self.mlp(
                    self.post_attention_layernorm(hidden_states))
            return hidden_states, present

    class RawConfig:
        """模型自报的 config（**带 `vocab_size`**：live 会话的前向契约要它）。"""

        def __init__(self, arch):
            self.vocab_size = int(arch.output_vocab_size)
            self.input_vocab_size = int(arch.vocab_size)
            self.hidden_size = int(arch.hidden_size)
            self.num_hidden_layers = int(arch.n_layers)
            self.num_attention_heads = int(arch.num_attention_heads)
            self.num_key_value_heads = int(arch.num_key_value_heads)
            self.head_dim = int(arch.head_dim)
            self.intermediate_size = int(arch.intermediate_size)
            self.rms_norm_eps = float(arch.rms_norm_eps)
            self.layer_norm_eps = float(arch.layer_norm_eps)
            self.rope_theta = float(arch.rope_theta)
            self.tie_word_embeddings = bool(arch.tied_embeddings)
            self.hidden_act = str(arch.activation)
            self.norm_kind = str(arch.norm_kind)
            self.norm_placement = str(arch.norm_placement)
            self.model_type = "atlas_raw_causal_lm"
            self.architectures = ["AtlasRawCausalLM"]
            self.is_encoder_decoder = False
            self.is_decoder = True
            self.use_cache = True
            self.torch_dtype = "float32"

        def to_dict(self):
            return dict(vars(self))

        def to_json(self):
            return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True)

    class RawKVCache:
        """KV 缓存：每层一组 (key, value)，**能报出当前序列长度**。"""

        def __init__(self, layers):
            self.layers = [tuple(item) for item in layers]

        def get_seq_length(self, layer_idx=0):
            if not self.layers:
                return 0
            return int(self.layers[layer_idx][0].shape[-2])

        def __len__(self):
            return len(self.layers)

        def __getitem__(self, index):
            return self.layers[index]

        def __iter__(self):
            return iter(self.layers)

    class RawOutput:
        """前向结果：`logits` + `past_key_values`（**不伪造缺失字段**）。"""

        def __init__(self, logits, past_key_values):
            self.logits = logits
            self.past_key_values = past_key_values

    class RawCausalLM(nn.Module):
        """**推断出来的因果解码器**：参数可枚举、参数可编辑、能前向、能带缓存解码。"""

        def __init__(self, arch, dtype=None):
            super().__init__()
            self.config = RawConfig(arch)
            self.embed_tokens = nn.Embedding(arch.vocab_size, arch.hidden_size)
            self.layers = nn.ModuleList(
                [RawDecoderLayer(arch, index) for index in range(arch.n_layers)])
            self.norm = RawNorm(arch.hidden_size, arch.norm_eps, arch.norm_kind)
            self.lm_head = nn.Linear(arch.hidden_size, arch.output_vocab_size, bias=False)
            if arch.tied_embeddings:
                self.lm_head.weight = self.embed_tokens.weight
            if dtype is not None:
                self.to(dtype)
                self.config.torch_dtype = str(dtype)

        def get_output_embeddings(self):
            return self.lm_head

        def can_generate(self):
            return True

        def _rotary(self, position_ids, dtype):
            head_dim = int(self.config.head_dim)
            theta = float(self.config.rope_theta)
            inv_freq = 1.0 / (theta ** (torch.arange(
                0, head_dim, 2, dtype=torch.float, device=position_ids.device) / head_dim))
            freqs = position_ids[..., None].float() * inv_freq
            emb = torch.cat((freqs, freqs), dim=-1)
            return emb.cos().to(dtype).unsqueeze(1), emb.sin().to(dtype).unsqueeze(1)

        def _attention_mask(self, attention_mask, bsz, q_len, past_len, dtype, device):
            kv_len = past_len + q_len
            q_pos = torch.arange(q_len, device=device) + past_len
            k_pos = torch.arange(kv_len, device=device)
            allowed = (k_pos.unsqueeze(0) <= q_pos.unsqueeze(1)).view(1, 1, q_len, kv_len)
            allowed = allowed.expand(bsz, 1, q_len, kv_len)
            if attention_mask is not None:
                mask = attention_mask
                if mask.dim() == 2:
                    if int(mask.shape[-1]) != kv_len:
                        raise ValueError(
                            "attention_mask 的长度 %d 与键长 %d 不一致"
                            % (int(mask.shape[-1]), kv_len))
                    allowed = allowed & mask.to(torch.bool)[:, None, None, :]
                elif mask.dim() == 4:
                    allowed = allowed & mask.to(torch.bool)
                else:
                    raise ValueError("attention_mask 的形状 %r 不认（要 2 维或 4 维）"
                                     % (tuple(mask.shape),))
            floor = torch.full((), torch.finfo(dtype).min, dtype=dtype, device=device)
            return torch.where(allowed, torch.zeros((), dtype=dtype, device=device), floor)

        def forward(self, input_ids, attention_mask=None, position_ids=None,
                    past_key_values=None, use_cache=True, **kwargs):
            if not torch.is_tensor(input_ids):
                input_ids = torch.as_tensor(input_ids, dtype=torch.long)
            if input_ids.dim() == 1:
                input_ids = input_ids.unsqueeze(0)
            if input_ids.dim() != 2:
                raise ValueError("input_ids 必须是 (batch, seq)，得到 %r"
                                 % (tuple(input_ids.shape),))
            bsz, q_len = int(input_ids.shape[0]), int(input_ids.shape[1])
            past_len = 0
            if past_key_values is not None:
                getter = getattr(past_key_values, "get_seq_length", None)
                if callable(getter):
                    past_len = int(getter())
                else:
                    from ..nodes.generation import cache_length
                    past_len = int(cache_length(past_key_values) or 0)
            if position_ids is None:
                position_ids = torch.arange(
                    past_len, past_len + q_len, device=input_ids.device
                ).unsqueeze(0).expand(bsz, q_len)
            hidden = self.embed_tokens(input_ids)
            cos, sin = self._rotary(position_ids, hidden.dtype)
            mask = self._attention_mask(attention_mask, bsz, q_len, past_len,
                                         hidden.dtype, hidden.device)
            presents = []
            for index, layer in enumerate(self.layers):
                past = past_key_values[index] if past_key_values is not None else None
                hidden, present = layer(hidden, (cos, sin), mask, past, use_cache)
                presents.append(present)
            hidden = self.norm(hidden)
            logits = self.lm_head(hidden)
            cache = RawKVCache(presents) if use_cache else None
            return RawOutput(logits=logits, past_key_values=cache)

    _CLASSES.update({
        "RawCausalLM": RawCausalLM, "RawConfig": RawConfig, "RawKVCache": RawKVCache,
        "RawOutput": RawOutput, "RawNorm": RawNorm,
        # 家族装配复用同一套前向数学（GGUF 的 gpt2 / 稀疏 MoE 骨架直接继承这两个），
        # 不另写第二份注意力/解码层实现。
        "RawAttention": RawAttention, "RawDecoderLayer": RawDecoderLayer, "RawMLP": RawMLP,
    })
    return _CLASSES


# --------------------------------------------------------------------- 适配器
@dataclass(frozen=True)
class ArtifactClaim:
    """裸工件的认领结论：**要么认领，要么说清为什么不认领**（不折成裸 false）。"""

    claimed: bool
    status: str
    detail: str

    def to_dict(self) -> Dict[str, Any]:
        return {"claimed": self.claimed, "status": self.status, "detail": self.detail}


#: 认领结论的状态词（与 base.py 的摄取三态同一套；只有真认领时出现 claimed）。
CLAIM_CLAIMED = "claimed"
CLAIM_MISSING = "missing"
CLAIM_NEEDS_BACKEND = "needs_backend"
CLAIM_UNDETERMINED = "undetermined"


class RawWeightsAdapter(ModelAdapter):
    """裸权重容器（只有数字）：**按张量名与形状**推断架构，装成一个能前向的模块。"""

    name = "raw"
    #: 本适配器**自己声明**它认的写法（拆解由 base.ModelAdapter.claims 统一做一次）
    kinds = ("raw:",)
    summary = "裸权重容器（safetensors / torch / numpy）：按张量名与形状推断架构后前向"
    capabilities = ("forward",)
    execution = execution_declaration(EXECUTION_READY, surface=["forward", "logits", "past_key_values", "parameters"])

    # ---- 认领判据：工件自身可验证的事实 --------------------------------------
    def claim_state(self, location: str) -> Dict[str, Any]:
        """裸位置（无前缀）的认领结论 + 原因状态（missing / needs_backend / undetermined）。

        `claimed` 是布尔接口（由 `adapters.spec.claim` 消费）；`status` 是**为什么**：
        读不出来一律是 `undetermined`，绝不折成「不是裸权重」这一语义结论。
        """
        return self._artifact_claim(location).to_dict()

    def claims_artifact(self, location: str) -> bool:
        """裸位置（无前缀）是不是**只有数字的权重**？

        判据是**读工件**：
          1. 按**容器字节**能读出张量清单（不是靠文件名/后缀）；
          2. 清单里有**解码层堆**（按层编号组织的注意力投影 + 前馈）。

        读不出来 ⇒ **不认领**（由注册表给出结构化的 `no_adapter`，并列出查过的适配器）
        与具名原因（`claim_state` / `artifact_refusal`），不把异常折成 false。
        """
        return self._artifact_claim(location).claimed

    def _artifact_claim(self, location: str) -> ArtifactClaim:
        loc = str(location)
        if not loc or not os.path.exists(loc):
            return ArtifactClaim(False, CLAIM_MISSING, "位置 %r 在本机不存在" % loc)
        try:
            index = weight_inference.read_tensor_index(loc)
        except weight_inference.UnsupportedContainer as exc:
            return ArtifactClaim(False, CLAIM_NEEDS_BACKEND,
                                 "读得出位置但张量清单读不出来：%s" % exc)
        except Exception as exc:
            # 读取失败是 undetermined：它**不是**「这份工件不是裸权重」这一结论。
            return ArtifactClaim(False, CLAIM_UNDETERMINED,
                                 "读取张量清单抛 %s: %s（读取失败，不是「不是裸权重」）"
                                 % (type(exc).__name__, exc))
        try:
            result = weight_inference.infer_architecture(index)
        except Exception as exc:
            return ArtifactClaim(False, CLAIM_UNDETERMINED,
                                 "读出 %d 个张量但推断不出架构：%s: %s"
                                 "（推断失败，不是「不是裸权重」）"
                                 % (len(index.tensors), type(exc).__name__, exc))
        if not result.has_decoder_stack:
            return ArtifactClaim(False, CLAIM_MISSING,
                                 "读出 %d 个张量，但里面没有解码层堆（不是能前向的因果权重）"
                                 % len(index.tensors))
        return ArtifactClaim(True, CLAIM_CLAIMED,
                             "读出 %d 个张量且含解码层堆" % len(index.tensors))

    # 裸位置为什么没被裸权重适配器认领（工件事实，不是猜；读不出来照实说）。
    def artifact_refusal(self, location: str) -> str:
        claim = self._artifact_claim(location)
        if claim.claimed:
            return ""
        return "%s: %s" % (claim.status, claim.detail)

    # ---- 装载 ---------------------------------------------------------------
    def load(self, spec: str, device: str = "cpu", **kw) -> Loaded:
        s = str(spec)
        scheme, location = self.claims(s) or ("", s)
        try:
            index = weight_inference.read_tensor_index(location)
        except weight_inference.UnsupportedContainer as exc:
            # 读不出张量清单也是**结构化拒绝**（不静默当成「没有权重」）
            raise RawWeightsUnsupported(
                [{"fact": "张量清单", "reason": str(exc)}]) from exc
        declared, declaration_path = self._read_declaration(location)
        result = weight_inference.infer_architecture(index, declared=declared)
        if not result.ok:
            raise RawWeightsUnsupported(result.missing)
        arch = result.architecture
        dtype = self._resolve_dtype(kw)
        values = self._load_values(index)
        model = self._build_model(arch, values, result, dtype)
        model = model.to(device).eval()
        name = self._declared_name(location)
        facts = {key: fact["value"] for key, fact in result.facts.items()}
        man = declare(model, name=name, extra={
            "spec": s, "device": device, "adapter": self.name,
            "container": index.kind, "architecture": facts,
            "architecture_facts": result.facts,
            "declaration": declaration_path,
            "convention_defaults": result.convention_defaults,
            "unmapped_tensors": list(result.unmapped),
        })
        man["execution"] = self.execution_for_load(device=device, container=index.kind)
        return Loaded(
            model=model, manifest=man,
            meta={"name": name, "spec": s, "device": device, "adapter": self.name,
                  "container": index.kind, "architecture": facts,
                  "declaration": declaration_path,
                  "convention_defaults": result.convention_defaults,
                  "unmapped_tensors": list(result.unmapped)},
            roles=man.get("roles") or {},
            row_source=self.row_source_for(scheme, location))

    # ---- 工件自己的声明 -----------------------------------------------------
    @staticmethod
    def _declaration_folder(location: str) -> str:
        path = str(location)
        if os.path.isdir(path):
            return path
        return os.path.dirname(os.path.abspath(path))

    @classmethod
    def _read_declaration(cls, location: str) -> Tuple[Dict[str, Any], str]:
        """读工件**自己**的声明（同目录的 `config.json`）——只取那几条数值事实。

        没有声明 ⇒ 返回空（事实由结构推断或约定默认补上，并在清单里标出来）。
        """
        folder = cls._declaration_folder(location)
        path = os.path.join(folder, "config.json")
        if not os.path.isfile(path):
            return {}, ""
        try:
            with open(path, encoding="utf-8") as handle:
                doc = json.load(handle)
        except (OSError, ValueError):
            return {}, ""
        if not isinstance(doc, dict):
            return {}, ""
        declared: Dict[str, Any] = {}
        for key in ("head_dim", "num_attention_heads", "num_key_value_heads",
                    "rms_norm_eps", "layer_norm_eps", "tie_word_embeddings",
                    "norm_placement"):
            if doc.get(key) is not None:
                declared[key] = doc[key]
        rope = doc.get("rope_theta")
        if rope is None:
            params = doc.get("rope_parameters")
            if isinstance(params, dict):
                rope = params.get("rope_theta")
        if rope is not None:
            declared["rope_theta"] = rope
        return declared, path

    # ---- 张量取值 ------------------------------------------------------------
    @staticmethod
    def _load_values(index: weight_inference.TensorIndex) -> Dict[str, Any]:
        import torch
        values: Dict[str, Any] = {}
        if index.kind == weight_inference.CONTAINER_SAFETENSORS:
            from safetensors.torch import load_file
            for shard in index.shards:
                values.update(load_file(str(shard), device="cpu"))
        elif index.kind == weight_inference.CONTAINER_TORCH:
            obj = torch.load(index.origin, map_location="cpu", weights_only=True)
            for key, value in obj.items():
                if torch.is_tensor(value):
                    values[str(key)] = value
        else:
            import numpy as np
            with np.load(index.origin, allow_pickle=False) as obj:
                for key in obj.files:
                    values[str(key)] = torch.from_numpy(np.array(obj[key]))
        return values

    @staticmethod
    def _resolve_dtype(kw: Dict[str, Any]) -> Any:
        value = kw.get("dtype", kw.get("torch_dtype"))
        if value is None:
            return None
        import torch
        if isinstance(value, str):
            resolved = getattr(torch, value.split(".")[-1], None)
            if not isinstance(resolved, torch.dtype):
                raise ValueError("不认的 dtype %r" % value)
            return resolved
        return value

    # ---- 装配 ---------------------------------------------------------------
    @staticmethod
    def _build_model(arch, values, result, dtype) -> Any:
        classes = _torch_classes()
        model = classes["RawCausalLM"](arch, dtype=dtype)
        canonical: Dict[str, Any] = {}
        for source, target in result.role_map.items():
            tensor = values.get(source)
            if tensor is None:
                continue
            if dtype is not None and getattr(tensor, "is_floating_point", None) and tensor.is_floating_point():
                tensor = tensor.to(dtype)
            canonical[target] = tensor
        missing_keys, unexpected_keys = model.load_state_dict(canonical, strict=False)
        allowed = {"lm_head.weight"} if arch.tied_embeddings else set()
        leftover = [key for key in missing_keys if key not in allowed]
        if leftover or list(unexpected_keys):
            raise RawWeightsUnsupported([{
                "fact": "参数装配",
                "reason": "推断出的结构与工件里的张量对不上：缺 %s，多 %s"
                          % (leftover, list(unexpected_keys))}])
        return model

    @staticmethod
    def _declared_name(location: str) -> str:
        """名字来自**解析出的位置**（目录名 / 文件名去后缀），不编造。"""
        path = str(location)
        base = os.path.basename(path.rstrip(os.sep))
        if os.path.isfile(path):
            base = os.path.splitext(base)[0]
        return base or path or "raw"

    # ---- 行集 ---------------------------------------------------------------
    def row_source_for(self, scheme: str, location: str) -> Optional[RowSource]:
        """工件目录自带 tokenizer 就交出去；没有 ⇒ `None`（不假装有行集）。"""
        folder = self._declaration_folder(location)
        if os.path.isfile(os.path.join(folder, "tokenizer.json")):
            return RowSource(tokenizer_path=folder)
        return None
