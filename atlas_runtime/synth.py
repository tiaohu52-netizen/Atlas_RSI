"""atlas_runtime.synth -- 参照架构（**架构无关性的证据载体**）

两个极小的模型，用来证明"探针与判据不写死架构"：
  DenseToy : 标准 decoder（embed → [attn + mlp] × N → norm → lm_head）
  MoEToy   : 同样的骨架，但前馈换成 **MoE**（router + experts）

**用法不是"测数值"，而是"证明同一套探针/判据在两种架构上都能跑"**：
  角色判定（declaration）应把 MoEToy 的 router/expert 认出来，
  而 probes/criteria 的代码**一行不改**。
"""
from __future__ import annotations
from atlas_runtime.py_discipline import default

import json
import math
from typing import Optional



from functools import lru_cache
from types import SimpleNamespace


class ToyConfig:
    def __init__(self, **kw):
        self.vocab_size = kw.get("vocab_size", default("vocab_size"))
        self.hidden_size = kw.get("hidden_size", default("hidden_size"))
        self.num_hidden_layers = kw.get("num_hidden_layers", default("num_hidden_layers"))
        self.num_attention_heads = kw.get("num_attention_heads", default("num_attention_heads"))
        self.num_key_value_heads = kw.get("num_key_value_heads", default("num_key_value_heads"))
        self.num_experts = kw["num_experts"]
        self.head_dim = self.hidden_size // self.num_attention_heads
        for k, v in kw.items():
            setattr(self, k, v)

    def to_json(self) -> str:
        d = {k: v for k, v in vars(self).items() if isinstance(v, (int, float, str, bool)) or v is None}
        return json.dumps(d)




@lru_cache(maxsize=1)
def _build():
    """首次真正取 torch 类时才导入；模块导入期不拉起重依赖。"""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class ToyAttention(nn.Module):
        def __init__(self, cfg: ToyConfig):
            super().__init__()
            self.num_heads = cfg.num_attention_heads
            self.num_kv = cfg.num_key_value_heads
            self.head_dim = cfg.head_dim
            self.scaling = 1.0 / math.sqrt(self.head_dim)
            h = cfg.hidden_size
            self.q_proj = nn.Linear(h, self.num_heads * self.head_dim, bias=False)
            self.k_proj = nn.Linear(h, self.num_kv * self.head_dim, bias=False)
            self.v_proj = nn.Linear(h, self.num_kv * self.head_dim, bias=False)
            self.o_proj = nn.Linear(self.num_heads * self.head_dim, h, bias=False)

        def forward(self, x):
            B, T, _ = x.shape
            q = self.q_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
            k = self.k_proj(x).view(B, T, self.num_kv, self.head_dim).transpose(1, 2)
            v = self.v_proj(x).view(B, T, self.num_kv, self.head_dim).transpose(1, 2)
            if self.num_kv != self.num_heads:
                rep = self.num_heads // self.num_kv
                k = k.repeat_interleave(rep, dim=1)
                v = v.repeat_interleave(rep, dim=1)
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            return self.o_proj(a.transpose(1, 2).reshape(B, T, -1))


    class ToyMLP(nn.Module):
        def __init__(self, cfg: ToyConfig):
            super().__init__()
            h = cfg.hidden_size
            self.gate_proj = nn.Linear(h, 4 * h, bias=False)
            self.up_proj = nn.Linear(h, 4 * h, bias=False)
            self.down_proj = nn.Linear(4 * h, h, bias=False)

        def forward(self, x):
            return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


    class ToyExpert(nn.Module):
        def __init__(self, cfg: ToyConfig):
            super().__init__()
            self.mlp = ToyMLP(cfg)

        def forward(self, x):
            return self.mlp(x)


    class ToyMoE(nn.Module):
        """router + experts。**router 名字不含 gate_proj** ⇒ 角色判定不能靠名字。"""
        def __init__(self, cfg: ToyConfig):
            super().__init__()
            self.router = nn.Linear(cfg.hidden_size, cfg.num_experts, bias=False)
            self.experts = nn.ModuleList([ToyExpert(cfg) for _ in range(cfg.num_experts)])
            self.top_k = 1

        def forward(self, x):
            B, T, H = x.shape
            logits = self.router(x)
            w = F.softmax(logits, dim=-1)
            topv, topi = w.topk(self.top_k, dim=-1)
            y = torch.zeros_like(x)
            for i, ex in enumerate(self.experts):
                mask = (topi[..., 0] == i)
                if mask.any():
                    wgt = topv[..., 0] * mask
                    y = y + wgt.unsqueeze(-1) * ex(x)
            return y


    class ToyLayer(nn.Module):
        def __init__(self, cfg: ToyConfig):
            super().__init__()
            self.self_attn = ToyAttention(cfg)
            self.post_attention_layernorm = nn.LayerNorm(cfg.hidden_size)
            if cfg.num_experts:
                self.mlp = ToyMoE(cfg)
            else:
                self.mlp = ToyMLP(cfg)
            self.input_layernorm = nn.LayerNorm(cfg.hidden_size)

        def forward(self, x):
            x = x + self.self_attn(self.input_layernorm(x))
            x = x + self.post_attention_layernorm(self.mlp(x))
            return x


    class ToyCausalLM(nn.Module):
        def __init__(self, cfg: ToyConfig):
            super().__init__()
            self.config = cfg
            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
            self.model.layers = nn.ModuleList([ToyLayer(cfg) for _ in range(cfg.num_hidden_layers)])
            self.model.norm = nn.LayerNorm(cfg.hidden_size)
            self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

        def encode(self, input_ids):
            x = self.model.embed_tokens(input_ids)
            for l in self.model.layers:
                x = l(x)
            return self.model.norm(x)

        def get_output_embeddings(self):
            return self.lm_head

        def forward(self, input_ids=None, **kw):
            return _Out(self.lm_head(self.encode(input_ids)))

        @torch.no_grad()
        def generate(self, input_ids, max_new_tokens: int = 1, observer=None,
                     on_token=None, eos_token_id: Optional[int] = None):
            """Low-memory greedy generation for worker-side observation.

            Keep only the growing ids and current logits. Token callbacks happen
            immediately, so generation observation does not retain a tensor tape.
            """
            ids = input_ids
            for step in range(int(max_new_tokens)):
                logits = self.forward(input_ids=ids).logits[:, -1, :]
                next_id = torch.argmax(logits, dim=-1, keepdim=True)
                ids = torch.cat([ids, next_id], dim=1)
                token = int(next_id[0, 0].detach().cpu())
                if observer is not None:
                    observer.observe_token(token, logits=logits, index=step + 1)
                elif on_token is not None:
                    on_token(token)
                if eos_token_id is not None and token == int(eos_token_id):
                    break
            return {"sequences": ids}


    class _Out:
        def __init__(self, logits):
            self.logits = logits
            self.hidden_states = None


    def dense_toy(**kw) -> ToyCausalLM:
        torch.manual_seed(kw.pop("seed", 0))
        return ToyCausalLM(ToyConfig(num_experts=0, **kw))


    def moe_toy(**kw) -> ToyCausalLM:
        torch.manual_seed(kw.pop("seed", 0))
        kw.setdefault("num_experts", 4)
        return ToyCausalLM(ToyConfig(**kw))


    def copy_toy(vocab_size: int = 16, **kw) -> ToyCausalLM:
        """A synthetic model with a **known copy mechanism**.

        The embedding is a cyclic permutation E (token i -> e_{i+1}); the single
        attention head attends to the current position and its output projection is
        E^{-1} - I. The residual therefore cancels the permutation and the logits
        become e_i, so the model copies the current token. Ablating that head leaves
        E, which predicts token i+1; the zeroed MLP is a control pathway.
        """
        torch.manual_seed(kw.pop("seed", 0))
        cfg = ToyConfig(
            vocab_size=vocab_size,
            hidden_size=vocab_size,
            num_hidden_layers=1,
            num_attention_heads=1,
            num_key_value_heads=1,
            num_experts=0,
            **kw,
        )
        model = ToyCausalLM(cfg)
        with torch.no_grad():
            eye = torch.eye(vocab_size)
            shift = torch.roll(eye, shifts=-1, dims=0)
            model.model.embed_tokens.weight.copy_(shift)
            model.lm_head.weight.copy_(eye)
            attn = model.model.layers[0].self_attn
            attn.q_proj.weight.copy_(20.0 * eye)
            attn.k_proj.weight.copy_(20.0 * eye)
            attn.v_proj.weight.copy_(eye)
            attn.o_proj.weight.copy_(torch.linalg.inv(shift).T - eye)
            model.model.layers[0].input_layernorm = nn.Identity()
            model.model.layers[0].post_attention_layernorm = nn.Identity()
            model.model.norm = nn.Identity()
            mlp = model.model.layers[0].mlp
            mlp.gate_proj.weight.zero_()
            mlp.up_proj.weight.zero_()
            mlp.down_proj.weight.zero_()
        return model.eval()

    return SimpleNamespace(
        ToyAttention=ToyAttention,
        ToyMLP=ToyMLP,
        ToyExpert=ToyExpert,
        ToyMoE=ToyMoE,
        ToyLayer=ToyLayer,
        ToyCausalLM=ToyCausalLM,
        _Out=_Out,
        dense_toy=dense_toy,
        moe_toy=moe_toy,
        copy_toy=copy_toy)


def __dir__():
    return sorted(set(globals()) | set(vars(_build())))


def __getattr__(name):
    built = _build()
    if hasattr(built, name):
        return getattr(built, name)
    raise AttributeError(name)
