#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""联合模型：两塔 + bridge 作为**一个** nn.Module。

与之前“冻结大塔提特征、再喂小塔”的拼接不同：

* ``big`` 与 ``small`` 都在同一个 ``forward`` 里运行；
* bridge 在 small 的第 ``small_layer`` 层注入 big 第 ``big_tap`` 层的 hidden；
* 不 detach、不在两塔之间做 no_grad；一次 loss、一次 backward；
* ``generate`` 也走同一个 ``forward``，推理侧没有第二条拼接路径。

基础权重默认冻结；``set_measure_mode`` 可临时打开全部参数的 requires_grad，
用于测联合场；LoRA 训练用 ``apply_joint_lora`` 把两塔与 bridge 一起纳入。

**三条纪律落在代码上**：

1. **不按名字认对象**（设计 §2.5 / §3.2 PY-5）。这里没有任何家族模块名表：
   * 联合对象的三桶（``small`` / ``big`` / ``bridge``）与 LoRA 掩码的划分口径来自声明数据
     ``atlas_runtime/data/joint_composition.json``；
   * bridge 的可包裹地址 = **该容器里所有带输入特征轴的二维权重缩并**（形状判据），
     不是写死的四个投影名；
   * 塔内掩码的排除项 = **输出头的形状判据**（``out_features == vocab_size``），
     不是 ``"lm_head" not in name`` 这类子串；
   * 参数扮演的角色 = 沿**声明地址祖先链**最近的一个已声明角色；角色权威只有一份
     （``atlas_runtime.declaration``，其判定消费 ``patterns/*.json`` 结构模式），
     取不到 ⇒ ``None``（缺声明），不归成 ``other`` 了事；
   * 层号 = 地址里最后一个纯数字段（只看形状，不看词表）。
2. **数值口径不藏在实现里**（PY-6 / PY-1）。注意力分数的 ``scale`` 与 q/k 归一化的
   ``norm_epsilon`` 都是**口径参数**：前者由 IR 求值给出（``atlas.attn`` 把 scale 声明成
   显式输入，数学就是 ``softmax(contract(q,k,head_dim) * scale, key)``），后者来自声明数据；
   Python 里一个魔术数都不留。
3. **导入期不拉起 torch / transformers**（设计 §3.2 PY-10）。需要 ``nn.Module`` 基类的
   四个类由 ``_build()`` 在**第一次被取用时**创建并缓存进模块全局；``JointConfig``、
   ``path_of`` 这些不依赖 torch 的名字照常可用。

联合生成目前使用完整前缀。
联合生成路径**全部** ``use_cache=False`` —— 联合 KV-cache 一条证据都没有，保持 ``missing``；
这里的结构事实只支持「结构可接 = 部分、数值可跑 = 有」，不支持训练有效 / 留出泛化 /
自由生成有效任何一档的说法。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple


from .. import data_tables

__all__ = [
    "GatedCrossAttentionBridge", "JointConfig", "JointModel", "LinearBridge", "LoraLinear",
    "bridge_contraction_addresses", "contraction_addresses", "declared_role", "layer_of",
    "parameter_roles", "path_of", "tower_names",
]

#: 联合对象的组成与掩码口径所在的声明数据表（``atlas_runtime/data/<TABLE>.json``）。
TABLE = "joint_composition"


def path_of(spec: str) -> str:
    """spec ⇒ 可装载位置：**注册表判定**（本模块不拆前缀，也不猜路径）。"""
    from .. import adapters as AD
    return AD.adapter_for(spec).require().location


def _text_model(model: "nn.Module") -> "nn.Module":
    """取 ``...ForConditionalGeneration`` 里的文本塔。"""
    root = getattr(model, "model")
    return getattr(root, "language_model", root)


def _text_config(config) -> object:
    """兼容 text-only config 与多模态嵌套 config。"""
    getter = getattr(config, "get_text_config", None)
    return getter() if callable(getter) else config


@dataclass
class JointConfig:
    """联合模型的结构参数。"""

    small: str
    big: str
    small_layer: int = 12
    big_tap: int = 14
    bridge_heads: int = 8
    bridge_gate_init: float = 0.1
    bridge_type: str = "xattn"
    dtype: str = "bfloat16"
    device: str = "cuda"

    def validate(self) -> None:
        if self.small_layer < 0 or self.big_tap < self.small_layer:
            raise ValueError(
                "需要 0 <= small_layer <= big_tap（big 的 tap 不能比 small 层更浅）"
            )
        if self.bridge_heads < 1:
            raise ValueError("bridge_heads 必须 >= 1")
        allowed = data_tables.entries(TABLE, "bridge_classes")
        if self.bridge_type not in allowed:
            raise ValueError("未知 bridge_type: %s（声明里只有 %s）"
                             % (self.bridge_type, sorted(allowed)))


# ---------------------------------------------------------------- 结构、桶与角色（数据 + 声明）
def tower_names() -> List[str]:
    """联合对象声明的桶（顺序照数据给）：小塔、大塔、bridge。"""
    return data_tables.names(TABLE, "towers")


def _bridge_bucket() -> str:
    return str(data_tables.entries(TABLE, "bridge_container"))


def _is_contraction(module: Any) -> bool:
    """是不是「带输入特征轴的二维权重缩并」：**形状判据**，不看模块叫什么。

    ``in_features`` 是缩并的接口事实（Linear / Conv1D 都有）；嵌入只有二维权重但没有
    输入特征轴 ⇒ 不算可包裹的缩并。
    """
    if isinstance(getattr(module, "in_features", None), int) \
            and isinstance(getattr(module, "out_features", None), int):
        return True
    weight = getattr(module, "weight", None)
    in_features = getattr(module, "in_features", None)
    if in_features is None:
        return False
    return weight is not None and getattr(weight, "ndim", 0) == 2


def _is_output_head(module: Any, vocab: Optional[int]) -> bool:
    """输出头判据：``out_features == vocab_size``（形状，不看名字）。

    ``vocab`` 取不到 ⇒ 判据不可用 ⇒ 不排除任何模块并让调用方知道这一塔的掩码没有形状
    依据；不把「不知道」折成「都算」或「都不算」。
    """
    if not vocab:
        return False
    out_features = getattr(module, "out_features", None)
    if isinstance(out_features, int):
        return out_features == int(vocab)
    weight = getattr(module, "weight", None)
    if weight is not None and getattr(weight, "ndim", 0) == 2:
        return int(weight.shape[0]) == int(vocab)
    return False


def contraction_addresses(container: Any, vocab: Optional[int] = None) -> List[str]:
    """一塔内可被 LoRA 包裹的缩并地址（排除输出头）；**按结构，不按名字**。"""
    out: List[str] = []
    for name, module in container.named_modules():
        if not name or not _is_contraction(module):
            continue
        if _is_output_head(module, vocab):
            continue
        out.append(name)
    return out


def bridge_contraction_addresses(bridge: Any) -> List[str]:
    """bridge 容器里占缩并槽位的**直接子模块**地址（数据规则 ``all_direct_contraction_children``）。"""
    prefix = "%s." % _bridge_bucket()
    return [prefix + name for name, module in bridge.named_children()
            if _is_contraction(module)]


def _vocab_of(container: Any) -> Optional[int]:
    config = getattr(container, "config", None)
    if config is None:
        return None
    vocab = getattr(_text_config(config), "vocab_size", None)
    return int(vocab) if isinstance(vocab, int) and vocab > 0 else None


def layer_of(address: str) -> int:
    """层号 = 地址里最后一个**纯数字**段（声明规则 ``last_numeric_path_segment``）。

    与家族命名无关（``layers.N`` / ``h.N`` / ``blocks.N`` / ``decoder.N`` 都给同一个答案）；
    取不到 ⇒ ``-1`` = 不在任何层里，不是「第 0 层」。
    """
    for part in reversed(str(address).split(".")):
        if part.isdigit():
            return int(part)
    return -1


#: 旧名字保持兼容（历史实验脚本 `joint_sim.py` 已于 2026-11-05 归档到 `Atlas/archive/experiment_scripts_20261105/`）。
_layer_of = layer_of


def declared_role(role_of_address: Dict[str, str], address: str) -> Optional[str]:
    """地址扮演的角色 = 沿**地址祖先链**最近的一个已声明角色。

    角色权威只有一份（模型自声明的 ``roles``）。这里不新增判据，只是把「叶子参数地址
    自己没有角色」这一事实沿树向上归到最近的那个声明。没有声明 ⇒ ``None``（缺）。
    """
    unlabeled = str(data_tables.entries(TABLE, "roles")["unlabeled"])
    parts = str(address).split(".")
    for i in range(len(parts), 0, -1):
        label = role_of_address.get(".".join(parts[:i]))
        if label and label != unlabeled:
            return label
    return None


def parameter_roles(model: Any) -> Dict[str, str]:
    """``参数地址 ⇒ 声明角色``：两塔走各自的声明，bridge 桶用它自己的角色标签。"""
    from ..declaration import declare

    role_labels = data_tables.entries(TABLE, "roles")
    bridge_bucket = _bridge_bucket()
    out: Dict[str, str] = {}
    for tower in tower_names():
        container = getattr(model, tower, None)
        if container is None:
            raise ValueError("联合对象没有声明里给出的桶 %r（声明与对象不一致）" % tower)
        if tower == bridge_bucket:
            for pname in dict(container.named_parameters()):
                out["%s.%s" % (tower, pname)] = str(role_labels["bridge_bucket"])
            continue
        manifest = declare(container, name=tower)
        role_of_address: Dict[str, str] = {}
        for row in manifest.get("tree") or []:
            name = str(row["name"])
            key = tower if name == "<root>" else "%s.%s" % (tower, name)
            role_of_address[key] = str(row["role"])
        for pname in dict(container.named_parameters()):
            role = declared_role(role_of_address, "%s.%s" % (tower, pname))
            if role is not None:
                out["%s.%s" % (tower, pname)] = role
    return out


def bridge_caliber() -> Dict[str, Any]:
    """bridge 的数值口径（``norm_epsilon`` 等）：来自声明数据，不是代码字面量（PY-6）。"""
    return dict(data_tables.entries(TABLE, "bridge_caliber"))


def _score_scale(head_dim: int) -> float:
    """注意力分数缩放 ``1/√d_head`` —— 由 **IR 求值**给出，不在 Python 里除（PY-1/PY-6）。

    ``atlas.attn`` 把 ``scale`` 声明成显式输入参数，所以这个数是**口径**的一部分，
    写进产物的 ``caliber.extra``；数学本体在 ``crates/atlas-formula/formulas/model_math.atlas``。
    """
    from .ir_step import score_scale_from_ir

    return score_scale_from_ir(int(head_dim))


# ---------------------------------------------------------------- 需要 torch 的类（惰性构建）
def _build() -> None:
    """第一次取用这些类名时才 ``import torch``，并在**这个函数里**定义它们（PY-10）。

    创建好的类缓存进模块全局，所以 ``isinstance`` 与 ``from … import X`` 拿到的始终是同一个
    对象；导入期一个重依赖都不拉。
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class GatedCrossAttentionBridge(nn.Module):
        """small hidden 作 query，big tap hidden 作 key/value 的**因果**桥。

        big 塔的 hidden 在位置 j 只含 0..j 的信息，但 small 的 query 在位置 i
        attend 到 j>i 仍会泄漏未来 token；这里显式加因果 mask（key <= query），
        只额外屏蔽 padding。

        q/k 先做 per-head RMS 归一化再算分数：Qwen3.5 的 RMSNorm hidden 单元素
        幅度约 0.17，默认 Linear 初始化会让 logits 标准差只有 4e-3，
        attention 近似均匀、q/k 梯度比 v/o 低三个数量级。归一化后 logits 回到
        O(1)，q/k 才真正可学。

        **算子由声明执行，Python 不产派生读数**（PY-1）：分数缩放 ``scale`` 与归一化下限
        ``norm_epsilon`` 都是构造时传入的**口径参数**；注意力那一步走 torch 的执行原语
        ``F.scaled_dot_product_attention``（= 执行 ``atlas.attn`` 声明的算子），不在这里手写
        ``softmax(QKᵗ·scale)``。
        """

        def __init__(self, d_small: int, d_big: int, heads: int, gate_init: float,
                     score_scale: float, norm_epsilon: float) -> None:
            super().__init__()
            if d_small % heads:
                raise ValueError("small hidden 必须能被 bridge_heads 整除")
            self.heads = heads
            self.dh = d_small // heads
            self.score_scale = float(score_scale)
            self.norm_epsilon = float(norm_epsilon)
            self.q_proj = nn.Linear(d_small, d_small, bias=False)
            self.k_proj = nn.Linear(d_big, d_small, bias=False)
            self.v_proj = nn.Linear(d_big, d_small, bias=False)
            self.o_proj = nn.Linear(d_small, d_small, bias=False)
            self.gate = nn.Parameter(torch.full((d_small,), float(gate_init)))

        def forward(
            self,
            small_h: "torch.Tensor",
            big_h: "torch.Tensor",
            key_mask: Optional["torch.Tensor"] = None,
        ) -> "torch.Tensor":
            """返回注入后的 small hidden；dtype 与输入一致。"""
            out_dtype = small_h.dtype
            q = small_h.float()
            kv = big_h.float()
            b, tq, _ = q.shape
            tk = kv.shape[1]
            head_shape = (self.dh,)
            qh = F.rms_norm(self.q_proj(q).view(b, tq, self.heads, self.dh).transpose(1, 2),
                            head_shape, eps=self.norm_epsilon)
            kh = F.rms_norm(self.k_proj(kv).view(b, tk, self.heads, self.dh).transpose(1, 2),
                            head_shape, eps=self.norm_epsilon)
            vh = self.v_proj(kv).view(b, tk, self.heads, self.dh).transpose(1, 2)
            # 因果：query 位置 i 只能看 key 位置 j <= i（big hidden 在 j 只含 0..j）；
            # 再叠加 padding 屏蔽。加性 mask 是执行原语的输入，不是 Python 里的派生读数。
            banned = torch.ones(tq, tk, dtype=torch.bool, device=q.device).triu(1)
            additive = torch.zeros(tq, tk, device=q.device, dtype=qh.dtype)
            additive = additive.masked_fill(banned, torch.finfo(additive.dtype).min)
            if key_mask is not None:
                additive = additive.expand(b, 1, tq, tk).masked_fill(
                    ~key_mask[:, None, None, :].bool(), torch.finfo(additive.dtype).min)
            ctx = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=additive,
                                                 scale=self.score_scale)
            ctx = ctx.transpose(1, 2).reshape(b, tq, -1)
            delta = torch.tanh(self.gate.float()) * self.o_proj(ctx)
            return (q + delta).to(out_dtype)

    class LinearBridge(nn.Module):
        """同位置线性桥：``Δh_l(i) = tanh(gate) ⊙ W b_t(i)``。

        ``W`` 是一个 ``d_big → d_small`` 的线性映射，不含跨位置读取。
        它与耦合求解器里同位置静态线性映射的口径一致，用作
        「只靠同位置线性够不够」的对照臂。
        """

        def __init__(self, d_small: int, d_big: int, gate_init: float) -> None:
            super().__init__()
            self.proj = nn.Linear(d_big, d_small, bias=False)
            self.gate = nn.Parameter(torch.full((d_small,), float(gate_init)))

        def forward(
            self,
            small_h: "torch.Tensor",
            big_h: "torch.Tensor",
            key_mask: Optional["torch.Tensor"] = None,
        ) -> "torch.Tensor":
            del key_mask
            out_dtype = small_h.dtype
            delta = torch.tanh(self.gate.float()) * self.proj(big_h.float())
            return (small_h.float() + delta).to(out_dtype)

    class LoraLinear(nn.Module):
        """冻结 base 的线性层 + 低秩增量；用于 bridge。"""

        def __init__(self, base: nn.Linear, rank: int, alpha: int) -> None:
            super().__init__()
            self.base = base
            for p in self.base.parameters():
                p.requires_grad_(False)
            self.rank = rank
            self.scaling = alpha / rank
            self.lora_A = nn.Parameter(
                torch.zeros(
                    rank,
                    base.in_features,
                    device=base.weight.device,
                    dtype=base.weight.dtype,
                )
            )
            self.lora_B = nn.Parameter(
                torch.zeros(
                    base.out_features,
                    rank,
                    device=base.weight.device,
                    dtype=base.weight.dtype,
                )
            )
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            return self.base(x) + (x @ self.lora_A.T @ self.lora_B.T) * self.scaling

    def _wrap_bridge_lora(bridge: nn.Module, rank: int, alpha: int) -> None:
        """bridge 的可包裹地址 = 它**所有带输入特征轴的二维缩并子模块**（结构判据，不列名字）。"""
        for name, module in list(bridge.named_children()):
            if _is_contraction(module):
                setattr(bridge, name, LoraLinear(module, rank, alpha))

    class JointModel(nn.Module):
        """两塔 + bridge 的单一联合模型。"""

        def __init__(self, cfg: JointConfig) -> None:
            super().__init__()
            from transformers import AutoModelForCausalLM, AutoTokenizer

            cfg.validate()
            self.cfg = cfg
            dtype = getattr(torch, cfg.dtype)
            self.tokenizer = AutoTokenizer.from_pretrained(path_of(cfg.small))
            self.small = AutoModelForCausalLM.from_pretrained(
                path_of(cfg.small), dtype=dtype
            ).to(cfg.device)
            self.big = AutoModelForCausalLM.from_pretrained(
                path_of(cfg.big), dtype=dtype
            ).to(cfg.device)
            if _text_config(self.small.config).vocab_size != _text_config(self.big.config).vocab_size:
                raise ValueError("两塔 vocab 不一致，不能共享 token 流")
            self.small_text = _text_model(self.small)
            self.big_text = _text_model(self.big)
            if len(self.small_text.layers) <= cfg.small_layer:
                raise ValueError("small_layer 超出小塔层数")
            if len(self.big_text.layers) <= cfg.big_tap:
                raise ValueError("big_tap 超出大塔层数")
            # bridge 类型 ⇒ 类的那一档也来自声明数据（表里只有两档：同位置线性 / 交叉注意力）。
            classes = {"cross_attention_bridge": GatedCrossAttentionBridge,
                       "linear_bridge": LinearBridge}
            bridge_kind = str(data_tables.entries(TABLE, "bridge_classes")[cfg.bridge_type])
            bridge_cls = classes[bridge_kind]
            bridge_kwargs = dict(
                d_small=_text_config(self.small.config).hidden_size,
                d_big=_text_config(self.big.config).hidden_size,
                gate_init=cfg.bridge_gate_init,
            )
            if bridge_cls is GatedCrossAttentionBridge:
                bridge_kwargs["heads"] = cfg.bridge_heads
                # 分数缩放 = 1/√d_head 由 IR 求值给出；归一化下限来自声明的口径表。
                # 两个数都不在 Python 里现算或写死（PY-1 / PY-6）。
                bridge_kwargs["score_scale"] = _score_scale(
                    bridge_kwargs["d_small"] // cfg.bridge_heads)
                bridge_kwargs["norm_epsilon"] = float(bridge_caliber()["norm_epsilon"])
            self.bridge = bridge_cls(**bridge_kwargs).to(cfg.device, dtype=torch.float32)
            self._big_hidden: Optional["torch.Tensor"] = None
            self._key_mask: Optional["torch.Tensor"] = None
            self._frozen_state: Optional[Dict[str, bool]] = None
            self._register_hooks()
            self.freeze_base()

        def _register_hooks(self) -> None:
            def capture(module, args, kwargs):
                del module
                h = kwargs.get("hidden_states", args[0] if args else None)
                self._big_hidden = h

            def inject(module, args, kwargs):
                del module
                h = kwargs.get("hidden_states", args[0] if args else None)
                if h is None or self._big_hidden is None:
                    return None
                new = self.bridge(h, self._big_hidden, self._key_mask)
                if args:
                    return (new,) + tuple(args[1:]), kwargs
                kw = dict(kwargs)
                kw["hidden_states"] = new
                return args, kw

            self.big_text.layers[self.cfg.big_tap].register_forward_pre_hook(
                capture, with_kwargs=True
            )
            self.small_text.layers[self.cfg.small_layer].register_forward_pre_hook(
                inject, with_kwargs=True
            )

        def freeze_base(self) -> None:
            """冻结两塔基础权重；bridge 始终可训。"""
            for p in self.small.parameters():
                p.requires_grad_(False)
            for p in self.big.parameters():
                p.requires_grad_(False)
            for p in self.bridge.parameters():
                p.requires_grad_(True)

        def set_measure_mode(self, enabled: bool = True) -> None:
            """测联合场时临时让两塔参数也可求梯度。"""
            if enabled:
                if self._frozen_state is None:
                    self._frozen_state = {n: p.requires_grad for n, p in self.named_parameters()}
                for p in self.parameters():
                    p.requires_grad_(True)
            else:
                if self._frozen_state is not None:
                    for n, p in self.named_parameters():
                        p.requires_grad_(self._frozen_state.get(n, p.requires_grad))
                    self._frozen_state = None
                else:
                    self.freeze_base()

        def forward(
            self,
            input_ids: "torch.Tensor",
            attention_mask: Optional["torch.Tensor"] = None,
            labels: Optional["torch.Tensor"] = None,
        ) -> Dict[str, "torch.Tensor"]:
            """一次联合前向；返回 logits 与可选 CE loss。

            两塔都 ``use_cache=False``：联合路径**没有** KV-cache 语义的对账证据，
            保持 ``missing``，不假设单塔 cache 能照搬到双塔 + bridge 上（边界文档 §3.2/§4）。
            """
            if attention_mask is None:
                attention_mask = torch.ones_like(input_ids)
            self._key_mask = attention_mask.to(input_ids.device)
            # 大塔先跑；hook 保存 tap 层输入，供小塔注入。
            self.big_text(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
            )
            out = self.small(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
            )
            logits = out.logits
            loss = None
            if labels is not None:
                loss = F.cross_entropy(
                    logits[:, :-1].float().reshape(-1, logits.shape[-1]),
                    labels[:, 1:].reshape(-1),
                    ignore_index=-100,
                )
            return {"logits": logits, "loss": loss, "big_hidden": self._big_hidden}

        @torch.no_grad()
        def generate(
            self,
            input_ids: "torch.Tensor",
            max_new_tokens: int = 8,
            eos_token_id: Optional[int] = None,
        ) -> "torch.Tensor":
            """推理也走同一个联合 forward：每步重跑两塔 + bridge（``use_cache=False``）。"""
            ids = input_ids
            for _ in range(max_new_tokens):
                out = self.forward(ids)
                nxt = out["logits"][:, -1, :].argmax(-1, keepdim=True)
                ids = torch.cat([ids, nxt], dim=1)
                if eos_token_id is not None and int(nxt[0, 0]) == int(eos_token_id):
                    break
            return ids

        def set_train_mode(self, enabled: bool = True) -> None:
            """只切换联合模型自身的 train/eval；两塔默认保持 eval。"""
            self.train(enabled)
            self.small.eval()
            self.big.eval()

        def parameter_groups(self) -> Iterable[Tuple[str, "torch.Tensor", str, Optional[str], int]]:
            """(name, param, tower, role, layer)：角色来自声明、层号来自地址形状，不按名字猜。"""
            roles = parameter_roles(self)
            for name, param in self.named_parameters():
                tower = name.split(".", 1)[0]
                yield (name, param, tower, roles.get(name), layer_of(name))

        def trainable_parameters(self) -> List["nn.Parameter"]:
            return [p for p in self.parameters() if p.requires_grad]

        def apply_joint_lora(
            self,
            rank: int = 16,
            alpha: int = 32,
            small_targets: Optional[List[str]] = None,
            big_targets: Optional[List[str]] = None,
            skip_inert_big: bool = True,
        ) -> None:
            """把 LoRA 挂到两塔；bridge 的缩并子模块也换成 LoRA 线性层。

            默认 ``skip_inert_big=True``：大塔只包 ``layer < big_tap``。tap 之后
            的参数不在联合前向到 loss 的图里（它们的输出被丢弃），包了也拿不到
            梯度；联合场里这些模块的 target/response 能量恒为 0。显式给
            ``big_targets`` 或传 ``skip_inert_big=False`` 可以关掉这个过滤。

            「哪些地址算缩并、哪个是输出头」全部走**结构判据**
            （``contraction_addresses`` / ``bridge_contraction_addresses``），本方法不写
            任何模块名字符串。
            """
            from peft import LoraConfig, get_peft_model

            def targets(container: nn.Module, max_layer: Optional[int] = None) -> List[str]:
                vocab = _vocab_of(container)
                if max_layer is None:
                    return sorted(contraction_addresses(container, vocab))
                # 按整模块名给目标，PEFT 的 list 匹配支持完整路径的后缀匹配。
                return sorted(
                    name
                    for name in contraction_addresses(container, vocab)
                    if 0 <= layer_of(name) <= max_layer
                )

            st = small_targets or targets(self.small)
            bt = big_targets or targets(
                self.big, self.cfg.big_tap - 1 if skip_inert_big else None
            )
            self.small = get_peft_model(
                self.small,
                LoraConfig(
                    r=rank,
                    lora_alpha=alpha,
                    lora_dropout=0.0,
                    bias="none",
                    task_type="CAUSAL_LM",
                    target_modules=st,
                    init_lora_weights="gaussian",
                ),
            )
            self.big = get_peft_model(
                self.big,
                LoraConfig(
                    r=rank,
                    lora_alpha=alpha,
                    lora_dropout=0.0,
                    bias="none",
                    task_type="CAUSAL_LM",
                    target_modules=bt,
                    init_lora_weights="gaussian",
                ),
            )
            _wrap_bridge_lora(self.bridge, rank, alpha)
            # 两塔基础权重仍冻结；只留下 LoRA 与 bridge。
            for p in self.small.parameters():
                p.requires_grad_(False)
            for p in self.big.parameters():
                p.requires_grad_(False)
            for n, p in self.small.named_parameters():
                if "lora_" in n:
                    p.requires_grad_(True)
            for n, p in self.big.named_parameters():
                if "lora_" in n:
                    p.requires_grad_(True)
            for p in self.bridge.parameters():
                p.requires_grad_(True)

        def save_joint_lora(self, path: str) -> None:
            """只落 LoRA 与 bridge；两塔基础权重不入盘。"""
            import torch

            state = {
                "cfg": self.cfg.__dict__,
                "small_lora": {
                    k: v for k, v in self.small.state_dict().items() if "lora_" in k
                },
                "big_lora": {
                    k: v for k, v in self.big.state_dict().items() if "lora_" in k
                },
                "bridge": self.bridge.state_dict(),
            }
            torch.save(state, path)

    globals().update({
        "GatedCrossAttentionBridge": GatedCrossAttentionBridge,
        "LinearBridge": LinearBridge,
        "LoraLinear": LoraLinear,
        "JointModel": JointModel,
        "_wrap_bridge_lora": _wrap_bridge_lora,
    })


def __getattr__(name: str) -> Any:
    """PEP 562：``__all__`` 里需要 torch 的名字在第一次取用时才构建（PY-10）。"""
    if name not in __all__:
        raise AttributeError("atlas_runtime.joint.model 没有 %r" % name)
    _build()
    value = globals().get(name)
    if value is None:
        raise AttributeError("atlas_runtime.joint.model 构建后仍没有 %r" % name)
    return value

