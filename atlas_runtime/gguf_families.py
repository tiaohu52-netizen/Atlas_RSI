"""atlas_runtime.gguf_families -- GGUF 的非 llama 骨架家族（GPT-2 融合 Conv1D / 稀疏 MoE）。

两份**家族特有**的前向语义；模块树沿用 `raw_weights` 的规范名，注意力 / 归一化 /
解码器层直接继承那一套实现（不另起第二份前向数学），这里只加家族差异：

  * `gpt2_conv1d`：
      - **融合 Conv1D 投影**：`c_attn` 的载荷是 (in, out) 布局（与 llama 的分离
        Q/K/V + (out, in) 口径不同）。布局表按**输出轴（ne1）**把它切成 q/k/v，
        再各自转置成 Linear 的 (out, in)。
      - **位置**：学出来的位置表 `wpe`，没有 RoPE（`_rotary` 不存在）。
      - **归一化**：LayerNorm，且这份工件的 ln 只带 weight（没有偏置张量）。
      - **前馈**：两矩阵 + GELU(tanh)（`c_fc` → `c_proj`），不是三矩阵 SwiGLU。
      - **输出**：tied（`wte` 兼作 `lm_head`）。
  * `moe_sparse`：
      - **层类型来自工件事实**：层前缀 + 布局表声明的路由张量存在 ⇒ 稀疏层，
        其余层是稠密 SwiGLU（不是按层号猜）。
      - **稀疏层**：softmax 路由 → top-k →（按布局表声明的约定决定是否重新归一化）
        → 专家加权和；专家 = `w2(silu(w1(x)) ⊙ w3(x))`。
"""
from __future__ import annotations

from typing import Any, Dict, Sequence

_CLASSES: Dict[str, Any] = {}


def _base() -> Dict[str, Any]:
    """规范模块类（与裸权重路径共用同一套实现）。"""
    from .adapters import raw_weights

    return raw_weights._torch_classes()


def build(kind: str, arch, facts: Dict[str, Any], *, moe_layers: Sequence[int] = (),
          dtype=None):
    """布局表的 `module` 字段 ⇒ 家族装配（代码里没有第二套命名表）。"""
    if kind == "gpt2_conv1d":
        return _gpt2(arch, facts, dtype)
    if kind == "moe_sparse":
        return _moe(arch, facts, moe_layers, dtype)
    raise ValueError("布局表的 module=%r 没有装配实现（可用的：gpt2_conv1d / moe_sparse）" % kind)


# ------------------------------------------------------------------ 共用小件
def _repeat_kv(x, n_rep: int):
    if n_rep == 1:
        return x
    batch, heads, seq, dim = x.shape
    return (x[:, :, None, :, :].expand(batch, heads, n_rep, seq, dim)
            .reshape(batch, heads * n_rep, seq, dim))


def _past_len(past_key_values) -> int:
    if past_key_values is None:
        return 0
    getter = getattr(past_key_values, "get_seq_length", None)
    if callable(getter):
        return int(getter())
    from .nodes.generation import cache_length

    return int(cache_length(past_key_values) or 0)


def _causal_mask(attention_mask, bsz: int, q_len: int, past_len: int, dtype, device):
    """因果 + 可选 padding 的加性掩码（与规范模块同一口径）。"""
    import torch

    kv_len = past_len + q_len
    q_pos = torch.arange(q_len, device=device) + past_len
    k_pos = torch.arange(kv_len, device=device)
    allowed = (k_pos.unsqueeze(0) <= q_pos.unsqueeze(1)).view(1, 1, q_len, kv_len)
    allowed = allowed.expand(bsz, 1, q_len, kv_len)
    if attention_mask is not None:
        mask = attention_mask
        if mask.dim() == 2:
            if int(mask.shape[-1]) != kv_len:
                raise ValueError("attention_mask 的长度 %d 与键长 %d 不一致"
                                 % (int(mask.shape[-1]), kv_len))
            allowed = allowed & mask.to(torch.bool)[:, None, None, :]
        elif mask.dim() == 4:
            allowed = allowed & mask.to(torch.bool)
        else:
            raise ValueError("attention_mask 的形状 %r 不认（要 2 维或 4 维）" % (tuple(mask.shape),))
    floor = torch.full((), torch.finfo(dtype).min, dtype=dtype, device=device)
    return torch.where(allowed, torch.zeros((), dtype=dtype, device=device), floor)


# ------------------------------------------------------------------ gpt2
def _gpt2(arch, facts: Dict[str, Any], dtype):
    import torch
    from torch import nn
    from torch.nn import functional as F

    base = _base()
    eps = float(facts.get("layer_norm_eps") or facts.get("rms_norm_eps") or 1e-05)
    positions = int(facts.get("n_positions") or 0)
    if positions <= 0:
        raise ValueError("gpt2 装配要 n_positions（学出来的位置表长度），工件没有给")

    class LayerNorm(nn.Module):
        """GPT-2 的 LayerNorm：**只有 weight**（这份工件的 ln 没有偏置张量）。"""

        def __init__(self, hidden):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(hidden))

        def forward(self, x):
            return F.layer_norm(x, (x.shape[-1],), self.weight, None, eps)

    class Attention(nn.Module):
        """融合投影已由布局表切成 q/k/v；这里只做**无 RoPE** 的因果注意力。"""

        def __init__(self):
            super().__init__()
            self.num_heads = int(arch.num_attention_heads)
            self.num_kv_heads = int(arch.num_key_value_heads)
            self.head_dim = int(arch.head_dim)
            self.n_rep = self.num_heads // self.num_kv_heads
            self.scaling = self.head_dim ** -0.5
            hidden = int(arch.hidden_size)
            self.q_proj = nn.Linear(hidden, self.num_heads * self.head_dim, bias=False)
            self.k_proj = nn.Linear(hidden, self.num_kv_heads * self.head_dim, bias=False)
            self.v_proj = nn.Linear(hidden, self.num_kv_heads * self.head_dim, bias=False)
            self.o_proj = nn.Linear(self.num_heads * self.head_dim, hidden, bias=False)

        def forward(self, x, attention_mask, past_key_value=None, use_cache=True):
            bsz, q_len = int(x.shape[0]), int(x.shape[1])
            q = self.q_proj(x).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
            k = self.k_proj(x).view(bsz, q_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(x).view(bsz, q_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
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

    class MLP(nn.Module):
        """两矩阵 + GELU(tanh)：`c_proj(gelu(c_fc(x)))`（GPT-2 口径，不是 SwiGLU）。"""

        def __init__(self):
            super().__init__()
            hidden = int(arch.hidden_size)
            inner = int(arch.intermediate_size)
            self.c_fc = nn.Linear(hidden, inner, bias=False)
            self.c_proj = nn.Linear(inner, hidden, bias=False)

        def forward(self, x):
            return self.c_proj(F.gelu(self.c_fc(x), approximate="tanh"))

    class Block(nn.Module):
        """pre-LN：`x = x + attn(ln_1(x)); x = x + mlp(ln_2(x))`。"""

        def __init__(self):
            super().__init__()
            hidden = int(arch.hidden_size)
            self.input_layernorm = LayerNorm(hidden)
            self.self_attn = Attention()
            self.post_attention_layernorm = LayerNorm(hidden)
            self.mlp = MLP()

        def forward(self, x, attention_mask, past_key_value=None, use_cache=True):
            attn_out, present = self.self_attn(self.input_layernorm(x), attention_mask,
                                               past_key_value, use_cache)
            x = x + attn_out
            x = x + self.mlp(self.post_attention_layernorm(x))
            return x, present

    class GPT2CausalLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = base["RawConfig"](arch)
            self.config.n_positions = positions
            self.config.model_type = "atlas_gguf_causal_lm"
            self.config.architectures = ["AtlasGGUFCausalLM"]
            self.embed_tokens = nn.Embedding(int(arch.vocab_size), int(arch.hidden_size))
            self.pos_embed = nn.Embedding(positions, int(arch.hidden_size))
            self.layers = nn.ModuleList([Block() for _ in range(int(arch.n_layers))])
            self.norm = LayerNorm(int(arch.hidden_size))
            self.lm_head = nn.Linear(int(arch.hidden_size), int(arch.output_vocab_size), bias=False)
            if arch.tied_embeddings:
                self.lm_head.weight = self.embed_tokens.weight
            if dtype is not None:
                self.to(dtype)
                self.config.torch_dtype = str(dtype)

        def get_output_embeddings(self):
            return self.lm_head

        def can_generate(self):
            return True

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
            past_len = _past_len(past_key_values)
            if position_ids is None:
                position_ids = torch.arange(
                    past_len, past_len + q_len, device=input_ids.device
                ).unsqueeze(0).expand(bsz, q_len)
            top = int(position_ids.max())
            if top >= positions:
                raise ValueError("位置 %d 超出学出来的位置表长度 %d" % (top, positions))
            hidden = self.embed_tokens(input_ids) + self.pos_embed(position_ids)
            mask = _causal_mask(attention_mask, bsz, q_len, past_len,
                                hidden.dtype, hidden.device)
            presents = []
            for index, layer in enumerate(self.layers):
                past = past_key_values[index] if past_key_values is not None else None
                hidden, present = layer(hidden, mask, past, use_cache)
                presents.append(present)
            hidden = self.norm(hidden)
            logits = self.lm_head(hidden)
            cache = base["RawKVCache"](presents) if use_cache else None
            return base["RawOutput"](logits=logits, past_key_values=cache)

    return GPT2CausalLM()


# ------------------------------------------------------------------ 稀疏 MoE
def _moe(arch, facts: Dict[str, Any], moe_layers: Sequence[int], dtype):
    import torch
    from torch import nn
    from torch.nn import functional as F

    base = _base()
    n_experts = int(facts["n_experts"])
    top_k = int(facts["n_experts_per_tok"])
    renormalize = bool(facts.get("routing_topk_renormalize"))
    hidden = int(arch.hidden_size)
    inner = int(facts.get("moe_intermediate_size") or arch.intermediate_size)
    sparse_layers = {int(index) for index in moe_layers}

    class Expert(nn.Module):
        """`w2(silu(w1(x)) ⊙ w3(x))`（GGUF 的 w1/w2/w3 = gate/down/up）。"""

        def __init__(self):
            super().__init__()
            self.w1 = nn.Linear(hidden, inner, bias=False)
            self.w2 = nn.Linear(inner, hidden, bias=False)
            self.w3 = nn.Linear(hidden, inner, bias=False)

        def forward(self, x):
            return self.w2(F.silu(self.w1(x)) * self.w3(x))

    class SparseMoE(nn.Module):
        def __init__(self):
            super().__init__()
            self.top_k = top_k
            self.renormalize = renormalize
            self.gate_inp = nn.Linear(hidden, n_experts, bias=False)
            self.experts = nn.ModuleList([Expert() for _ in range(n_experts)])

        def forward(self, x):
            logits = self.gate_inp(x)
            probs = F.softmax(logits.float(), dim=-1)
            values, indices = torch.topk(probs, self.top_k, dim=-1)
            if self.renormalize:
                values = values / values.sum(dim=-1, keepdim=True)
            weights = values.to(x.dtype)
            out = torch.zeros_like(x)
            for index in range(n_experts):
                hit = indices == index
                if not bool(hit.any()):
                    continue
                value = self.experts[index](x)
                for slot in range(self.top_k):
                    mask = hit[..., slot].unsqueeze(-1)
                    out = out + torch.where(
                        mask, value * weights[..., slot].unsqueeze(-1),
                        torch.zeros((), dtype=x.dtype, device=x.device))
            return out

    class Layer(base["RawDecoderLayer"]):
        """规范解码器层；稀疏层只把 `mlp` 换成路由 + 专家。"""

        def __init__(self, arch, layer_idx, sparse):
            super().__init__(arch, layer_idx)
            if sparse:
                self.mlp = SparseMoE()

    class MoECausalLM(base["RawCausalLM"]):
        def __init__(self):
            super().__init__(arch, dtype=None)
            self.config.num_local_experts = n_experts
            self.config.num_experts_per_tok = top_k
            self.layers = nn.ModuleList([
                Layer(arch, index, index in sparse_layers)
                for index in range(int(arch.n_layers))])
            if dtype is not None:
                self.to(dtype)
                self.config.torch_dtype = str(dtype)

    return MoECausalLM()
