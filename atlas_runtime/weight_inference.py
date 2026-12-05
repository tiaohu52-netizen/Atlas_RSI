"""atlas_runtime.weight_inference -- **从张量名与形状推断架构**（不看文件名、不认家族）。

缺口（本次实测）：`atlas_runtime/weights.py` 的 `container_kind()` 只按**容器字节**
判型，返回 `"gguf"` / `"safetensors"` / `""`。裸权重文件（单个 `.safetensors` 没有
`config.json`、torch `.pt`/`.bin`、numpy `.npy`/`.npz`）因此**没有任何适配器
认领** ⇒ 注册表给 `no_adapter`；`hf_generic` 的 `claims_artifact` 问的是
「transformers 能否在这个位置读到**模型声明**」，没有 config 就认领不了。

本模块补上这一段：**只看张量名与形状**把架构推断出来。

三条纪律
--------
1. **不读文件名**：容器判型看字节（safetensors 的「8 字节小端长度 + JSON 头」、
   torch 的 zip 序列化、numpy 的 NPY/NPZ 魔数）。文件名只用来选*读取器*，
   永远不作为证据。
2. **不预设家族白名单**：判定靠**结构角色词 + 形状自洽**——一套 q/k/v/o 投影、
   一套 gate/up/down 前馈、逐层归一化、最终归一化、词嵌入表。任何家族只要长这样
   都能认；长不像样就**拒绝**（并写清缺哪条事实）。
3. **缺事实就说不缺**：每条事实带 `source`（`tensor-shape` / `declaration` /
   `convention-default`）与 `evidence`（哪些张量支撑它）。推断不出来的写成
   `missing` 条目——**不猜、不用随机权重兜底、不回落成恒等映射**。

本模块只做**推断**（纯 stdlib，导入期不碰 torch/numpy）；把张量变成可前向的模型是
`atlas_runtime/adapters/raw_weights.py` 的事。
"""
from __future__ import annotations

import json
import os
import struct
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

# --------------------------------------------------------------------- 容器种类
CONTAINER_SAFETENSORS = "safetensors"
CONTAINER_TORCH = "torch"
CONTAINER_NUMPY = "numpy"

#: **约定默认**（工件没有声明时用；用了就必须在结果里标成 `convention-default`）。
#: 它们是 transformers 通行的标量约定，不是对某个家族的猜测。
CONVENTION_DEFAULTS: Dict[str, float] = {
    "rope_theta": 10000.0,
    "rms_norm_eps": 1e-6,
    "layer_norm_eps": 1e-12,
}


class UnsupportedContainer(ValueError):
    """这个位置**读不出张量清单**（不是权重容器 / 容器损坏 / 不是扁平权重表）。"""


# --------------------------------------------------------------------- 张量清单
@dataclass(frozen=True)
class TensorIndex:
    """一个容器里的张量清单：**名字 → 形状**（只看形状，值由调用方自己读）。"""

    kind: str
    tensors: Dict[str, Tuple[int, ...]]
    origin: str = ""
    shards: Tuple[str, ...] = ()

    def names(self) -> List[str]:
        return sorted(self.tensors)

    def __len__(self) -> int:
        return len(self.tensors)


def _safetensors_header(path: str) -> Dict[str, Tuple[int, ...]]:
    """safetensors 头：**8 字节小端长度 + 一个 JSON 对象**（只看字节）。"""
    size = os.path.getsize(path)
    with open(path, "rb") as handle:
        head = handle.read(8)
        if len(head) < 8:
            raise UnsupportedContainer("safetensors 头不足 8 字节：%s" % path)
        length = struct.unpack("<Q", head)[0]
        if not (0 < length <= size - 8):
            raise UnsupportedContainer(
                "safetensors 头长度 %d 落在文件大小之外（%d 字节）：%s"
                % (length, size, path))
        raw = handle.read(length)
    try:
        doc = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise UnsupportedContainer("safetensors 头不是 JSON：%s（%s）" % (path, exc))
    if not isinstance(doc, dict):
        raise UnsupportedContainer("safetensors 头不是对象：%s" % path)
    out: Dict[str, Tuple[int, ...]] = {}
    for name, spec in doc.items():
        if name == "__metadata__" or not isinstance(spec, Mapping):
            continue
        shape = spec.get("shape")
        if not isinstance(shape, (list, tuple)):
            continue
        out[str(name)] = tuple(int(d) for d in shape)
    if not out:
        raise UnsupportedContainer("safetensors 头里没有张量：%s" % path)
    return out


def _torch_index(path: str) -> Dict[str, Tuple[int, ...]]:
    """torch 权重容器（`torch.save` 的扁平权重表）。"""
    import torch
    try:
        obj = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except Exception:
        obj = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(obj, Mapping):
        raise UnsupportedContainer("torch 容器里不是「名字 → 张量」的映射：%s" % path)
    out: Dict[str, Tuple[int, ...]] = {}
    for key, value in obj.items():
        shape = getattr(value, "shape", None)
        if shape is None:
            continue
        out[str(key)] = tuple(int(d) for d in shape)
    if not out:
        raise UnsupportedContainer("torch 容器里没有张量：%s" % path)
    return out


def _numpy_index(path: str) -> Dict[str, Tuple[int, ...]]:
    """numpy 权重容器（`.npz`：名字 → 数组）。单个 `.npy` 没有名字结构 ⇒ 不认。"""
    import numpy as np
    obj = np.load(path, allow_pickle=False)
    if isinstance(obj, np.ndarray):
        raise UnsupportedContainer(
            "numpy 单数组没有张量名结构（不是模型权重表）：%s" % path)
    out: Dict[str, Tuple[int, ...]] = {}
    for key in obj.files:
        out[str(key)] = tuple(int(d) for d in obj[key].shape)
    if not out:
        raise UnsupportedContainer("numpy 容器里没有张量：%s" % path)
    return out


def _merge(base: Dict[str, Tuple[int, ...]], extra: Dict[str, Tuple[int, ...]],
           origin: str) -> Dict[str, Tuple[int, ...]]:
    """合并多个容器的清单；**同名张量冲突 ⇒ 明确失败**（不静默覆盖）。"""
    clash = sorted(set(base) & set(extra))
    if clash:
        raise UnsupportedContainer(
            "多个权重容器给出同名张量（%s…，共 %d 个）：%s ⇒ 不知道该用哪一份"
            % (", ".join(clash[:3]), len(clash), origin))
    base.update(extra)
    return base


def _read_dir_index(path: str) -> TensorIndex:
    """目录：**按容器字节**读里面的权重（分片索引 / safetensors / torch / numpy）。"""
    shards: List[str] = []
    merged: Dict[str, Tuple[int, ...]] = {}
    index_path = os.path.join(path, "model.safetensors.index.json")
    if os.path.isfile(index_path):
        with open(index_path, encoding="utf-8") as handle:
            doc = json.load(handle)
        weight_map = (doc or {}).get("weight_map") or {}
        for filename in sorted(set(weight_map.values())):
            shard = os.path.join(path, str(filename))
            if not os.path.isfile(shard):
                continue
            merged = _merge(merged, _safetensors_header(shard), shard)
            shards.append(shard)
        if merged:
            return TensorIndex(CONTAINER_SAFETENSORS, merged, path, tuple(shards))
    for filename in sorted(os.listdir(path)):
        shard = os.path.join(path, filename)
        if not os.path.isfile(shard):
            continue
        try:
            merged = _merge(merged, _safetensors_header(shard), shard)
        except UnsupportedContainer:
            continue
        shards.append(shard)
    if merged:
        return TensorIndex(CONTAINER_SAFETENSORS, merged, path, tuple(shards))
    for filename in sorted(os.listdir(path)):
        candidate = os.path.join(path, filename)
        if not os.path.isfile(candidate):
            continue
        try:
            return read_tensor_index(candidate)
        except UnsupportedContainer:
            continue
    raise UnsupportedContainer("目录里没有可读的张量清单：%s" % path)


def read_tensor_index(location: str) -> TensorIndex:
    """位置 → 张量清单（**按容器字节判型**，不看文件名）。

    顺序：safetensors（纯 stdlib，最快）→ torch → numpy。任何一种都读不出来就
    抛 :class:`UnsupportedContainer`——**不返回空清单**（空清单会被当成「没有权重」
    而静默通过）。
    """
    path = str(location)
    if os.path.isdir(path):
        return _read_dir_index(path)
    if not os.path.isfile(path):
        raise UnsupportedContainer("位置不存在：%s" % path)
    try:
        tensors = _safetensors_header(path)
    except UnsupportedContainer:
        tensors = None
    if tensors is not None:
        return TensorIndex(CONTAINER_SAFETENSORS, tensors, path, (path,))
    for reader, kind in ((_torch_index, CONTAINER_TORCH), (_numpy_index, CONTAINER_NUMPY)):
        try:
            tensors = reader(path)
        except Exception:
            tensors = None
        if tensors is not None:
            return TensorIndex(kind, tensors, path, (path,))
    raise UnsupportedContainer(
        "这个位置读不出张量清单（既不是 safetensors 头，也不是 torch/numpy 权重表）：%s"
        % path)


# ------------------------------------------------------------------ 结构角色词
# 这些是**结构位置词**（张量名里承担什么角色），**不是家族名单**：
# 任何家族只要用这些角色词组织权重就能被认出来，不看它叫什么、也不看文件名。
_ROLE_QUERY = ("q_proj", "wq", "query_proj")
_ROLE_KEY = ("k_proj", "wk", "key_proj")
_ROLE_VALUE = ("v_proj", "wv", "value_proj")
_ROLE_OUT = ("o_proj", "wo", "out_proj", "dense_proj")
_ROLE_GATE = ("gate_proj",)
_ROLE_UP = ("up_proj",)
_ROLE_DOWN = ("down_proj",)
_ROLE_Q_NORM = ("q_norm",)
_ROLE_K_NORM = ("k_norm")
_ROLE_EMBED = ("embed_tokens", "tok_embeddings", "word_embeddings", "wte",
               "embed_in", "input_embeddings", "embeddings")
_ROLE_OUTPUT = ("lm_head", "embed_out", "output_embeddings", "embeddings_out",
                "logits", "head", "output")
#: 逐层归一化：**前置**（名字自己说了它在子层之前）与**后置**两套词
_NORM_PRE_ATTN = ("input_layernorm", "attention_norm", "attn_norm")
_NORM_PRE_MLP = ("post_attention_layernorm", "ffn_norm", "mlp_norm")
_NORM_POST_ATTN = ("ln_1",)
_NORM_POST_MLP = ("ln_2",)
#: 归一化张量的后缀（决定它是 weight 还是 bias —— RMSNorm 只有 weight）
_SUFFIXES = ("weight", "bias")


def _role_segments(name: str) -> List[str]:
    """张量名去掉末尾的 `weight`/`bias` ⇒ 剩下的最后一段就是**角色词**。"""
    parts = str(name).split(".")
    while parts and parts[-1] in _SUFFIXES:
        parts = parts[:-1]
    return parts


@dataclass
class LayerFacts:
    """一层的角色事实（角色 → 源张量名 / 形状）。"""

    index: int
    roles: Dict[str, str] = field(default_factory=dict)
    shapes: Dict[str, Tuple[int, ...]] = field(default_factory=dict)
    biased: Dict[str, bool] = field(default_factory=dict)


@dataclass
class Architecture:
    """推断出来的架构（每条都有出处，见 `InferenceResult.facts`）。"""

    n_layers: int = 0
    hidden_size: int = 0
    intermediate_size: int = 0
    vocab_size: int = 0
    output_vocab_size: int = 0
    num_attention_heads: int = 0
    num_key_value_heads: int = 0
    head_dim: int = 0
    norm_kind: str = ""
    norm_placement: str = ""
    activation: str = ""
    attention_bias: bool = False
    mlp_bias: bool = False
    qk_norm: bool = False
    tied_embeddings: bool = False
    is_moe: bool = False
    n_experts: int = 0
    rope_theta: float = CONVENTION_DEFAULTS["rope_theta"]
    rms_norm_eps: float = CONVENTION_DEFAULTS["rms_norm_eps"]
    layer_norm_eps: float = CONVENTION_DEFAULTS["layer_norm_eps"]
    norm_eps: float = CONVENTION_DEFAULTS["rms_norm_eps"]


@dataclass
class InferenceResult:
    """推断结果：事实（含出处）+ 缺失的事实清单。"""

    architecture: Optional[Architecture] = None
    facts: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    missing: List[Dict[str, str]] = field(default_factory=list)
    role_map: Dict[str, str] = field(default_factory=dict)
    unmapped: List[str] = field(default_factory=list)
    has_decoder_stack: bool = False

    @property
    def ok(self) -> bool:
        """没有缺失事实 ⇒ 架构完整；否则**必须拒绝**（不猜）。"""
        return not self.missing

    @property
    def convention_defaults(self) -> List[str]:
        """哪些事实用的是**约定默认**（工件没有声明）——调用方必须把它标出来。"""
        return sorted(name for name, fact in self.facts.items()
                      if fact.get("source") == "convention-default")

    def reason(self) -> str:
        if not self.missing:
            return ""
        return "；".join("%s（%s）" % (m["fact"], m["reason"]) for m in self.missing)


def _fact(facts: Dict[str, Dict[str, Any]], name: str, value: Any,
          source: str, evidence: Sequence[str] = ()) -> None:
    facts[name] = {"value": value, "source": source, "evidence": list(evidence)}


def _missing(missing: List[Dict[str, str]], fact: str, reason: str) -> None:
    missing.append({"fact": str(fact), "reason": str(reason)})


def _canonical(role: str, layer: int, placement: str) -> str:
    """角色 → **规范化**的参数名（模型的参数名与工件里的名字无关）。"""
    if role == "norm_attn":
        stem = "ln_1" if placement == "post" else "input_layernorm"
    elif role == "norm_mlp":
        stem = "ln_2" if placement == "post" else "post_attention_layernorm"
    else:
        stem = {
            "query": "self_attn.q_proj", "key": "self_attn.k_proj",
            "value": "self_attn.v_proj", "out": "self_attn.o_proj",
            "q_norm": "self_attn.q_norm", "k_norm": "self_attn.k_norm",
            "gate": "mlp.gate_proj", "up": "mlp.up_proj", "down": "mlp.down_proj",
        }.get(role, role)
    return "layers.%d.%s" % (layer, stem)


def _suffix(name: str) -> str:
    """张量名的结尾（weight / bias）⇒ **规范化参数名**的结尾。"""
    return ".bias" if str(name).endswith(".bias") else ".weight"

def _classify(name: str, shape: Tuple[int, ...]
              ) -> Tuple[str, str, Optional[int]]:
    """张量 → `("global"|"layer", 角色, 层号)`。角色认不出 ⇒ `("other", "", None)`。"""
    parts = str(name).split(".")
    layer_index: Optional[int] = None
    digit_pos = -1
    for position, part in enumerate(parts):
        if part.isdigit():
            layer_index = int(part)
            digit_pos = position
            break
    stem = _role_segments(name)
    if not stem:
        return "other", "", None
    last = stem[-1]
    if layer_index is not None:
        # 层以下的**更深**的数字段（专家组之类）不是层级的角色 ⇒ 不认作层角色
        if any(part.isdigit() for part in parts[digit_pos + 1:]):
            return "other", "", layer_index
    if layer_index is None:
        if last in _ROLE_OUTPUT and len(shape) == 2:
            return "global", "output", None
        if last in _ROLE_EMBED and len(shape) == 2:
            if "position" in last.lower() or "token_type" in last.lower():
                return "global", "position_table", None
            return "global", "embed", None
        if "norm" in last.lower() and len(shape) == 1:
            return "global", "final_norm", None
        return "other", "", None
    if last in _ROLE_QUERY:
        role = "query"
    elif last in _ROLE_KEY:
        role = "key"
    elif last in _ROLE_VALUE:
        role = "value"
    elif last in _ROLE_OUT:
        role = "out"
    elif last in _ROLE_GATE:
        role = "gate"
    elif last in _ROLE_UP:
        role = "up"
    elif last in _ROLE_DOWN:
        role = "down"
    elif last in _ROLE_Q_NORM:
        role = "q_norm"
    elif last in _ROLE_K_NORM:
        role = "k_norm"
    elif last in _NORM_PRE_ATTN:
        role = "norm_attn"
    elif last in _NORM_PRE_MLP:
        role = "norm_mlp"
    elif last in _NORM_POST_ATTN:
        role = "norm_attn"
    elif last in _NORM_POST_MLP:
        role = "norm_mlp"
    else:
        return "other", "", layer_index
    return "layer", role, layer_index


def infer_architecture(index: TensorIndex,
                       declared: Optional[Mapping[str, Any]] = None) -> InferenceResult:
    """**只看张量名与形状**推断架构。

    `declared` 是工件**自己的声明**（同目录的 `config.json` 里那几条数值事实），
    用来补权重里根本不可能携带的标量（头维度、RoPE 基准、归一化 ε）与工件对
    归一化位置的明说；每条事实的 `source` 会记下它到底从哪来。

    推断不出来的写进 `missing`——调用方据此**结构化拒绝**，不许猜。
    """
    declared = dict(declared or {})
    facts: Dict[str, Dict[str, Any]] = {}
    missing: List[Dict[str, str]] = []
    role_map: Dict[str, str] = {}
    unmapped: List[str] = []
    arch = Architecture()

    layers: Dict[int, LayerFacts] = {}
    globals_: Dict[str, List[Tuple[str, Tuple[int, ...]]]] = {}

    for name in sorted(index.tensors):
        shape = index.tensors[name]
        kind, role, layer_index = _classify(name, shape)
        if kind == "layer" and layer_index is not None:
            entry = layers.setdefault(layer_index, LayerFacts(layer_index))
            entry.roles[role] = name
            entry.shapes[role] = shape
            if str(name).endswith(".bias"):
                entry.biased[role] = True
        elif kind == "global":
            globals_.setdefault(role, []).append((name, shape))
        else:
            unmapped.append(name)

    # ---- 层数 -------------------------------------------------------------
    layer_ids = sorted(layers)
    arch.n_layers = len(layer_ids)
    result = InferenceResult(architecture=arch, facts=facts, missing=missing,
                              role_map=role_map, unmapped=unmapped)
    result.has_decoder_stack = bool(layer_ids)
    if not layer_ids:
        _missing(missing, "解码层结构",
                 "张量清单里没有按层编号组织的解码层（找不到 <容器>.<层号>.* 的结构）")
        return result
    if layer_ids != list(range(len(layer_ids))):
        _missing(missing, "层索引连续性", "层号不连续：%s" % layer_ids)
    _fact(facts, "n_layers", arch.n_layers, "tensor-shape",
          [layers[i].roles.get("query", "") for i in layer_ids])

    first = layers[layer_ids[0]]

    # ---- 每层角色是否齐全 --------------------------------------------------
    required = ("query", "key", "value", "out", "gate", "up", "down")
    for layer_id in layer_ids:
        entry = layers[layer_id]
        gaps = [role for role in required if role not in entry.roles]
        if gaps:
            _missing(missing, "第 %d 层的结构" % layer_id,
                     "缺少角色：%s" % "、".join(gaps))
    if any(m["fact"].startswith("第 ") for m in missing):
        return result

    # ---- 词表 -------------------------------------------------------------
    embed = globals_.get("embed") or []
    if not embed:
        _missing(missing, "词表维度证据",
                 "没有 2 维的词嵌入表（找不到 embed_tokens / word_embeddings 这类张量）")
    else:
        name, shape = embed[0]
        arch.vocab_size = int(shape[0])
        _fact(facts, "vocab_size", arch.vocab_size, "tensor-shape", [name])

    # ---- 输出头 / tied ----------------------------------------------------
    output = globals_.get("output") or []
    if output:
        name, shape = output[0]
        arch.output_vocab_size = int(shape[0])
        arch.tied_embeddings = False
        _fact(facts, "output_vocab_size", arch.output_vocab_size, "tensor-shape", [name])
        _fact(facts, "tied_embeddings", False, "tensor-shape",
              ["工件里有独立的输出头张量 %s" % name])
    else:
        arch.output_vocab_size = arch.vocab_size
        arch.tied_embeddings = True
        _fact(facts, "tied_embeddings", True, "tensor-shape",
              ["工件里没有独立的输出头张量 ⇒ 输出头即词嵌入"])
        if declared.get("tie_word_embeddings") is False:
            _missing(missing, "输出头权重",
                     "工件声明 tie_word_embeddings=false，但权重里没有独立的输出头张量")

    # ---- hidden -----------------------------------------------------------
    hidden_candidates: Dict[str, int] = {}
    if embed:
        hidden_candidates["词嵌入表的列数"] = int(embed[0][1][1])
    for role in ("query", "gate"):
        shape = first.shapes.get(role)
        if shape and len(shape) == 2:
            hidden_candidates["%s 投影的输入维" % role] = int(shape[1])
    if "norm_attn" in first.shapes:
        hidden_candidates["逐层归一化的宽度"] = int(first.shapes["norm_attn"][0])
    if not hidden_candidates:
        _missing(missing, "隐藏维度证据", "没有任何张量给出隐藏维度")
    elif len(set(hidden_candidates.values())) != 1:
        _missing(missing, "隐藏维度证据",
                 "各处的隐藏维度不自洽：%s"
                 % "、".join("%s=%d" % kv for kv in sorted(hidden_candidates.items())))
    else:
        arch.hidden_size = next(iter(hidden_candidates.values()))
        _fact(facts, "hidden_size", arch.hidden_size, "tensor-shape",
              sorted(hidden_candidates))

    # ---- 注意力：头数与头维 ----------------------------------------------
    q_shape = first.shapes.get("query") or ()
    k_shape = first.shapes.get("key") or ()
    v_shape = first.shapes.get("value") or ()
    o_shape = first.shapes.get("out") or ()
    q_norm_shape = first.shapes.get("q_norm")
    k_norm_shape = first.shapes.get("k_norm")
    arch.qk_norm = bool(q_norm_shape or k_norm_shape)
    head_dim = 0
    if q_norm_shape and k_norm_shape:
        if int(q_norm_shape[0]) != int(k_norm_shape[0]):
            _missing(missing, "头维度证据",
                     "q_norm 与 k_norm 的宽度不同：%d vs %d"
                     % (int(q_norm_shape[0]), int(k_norm_shape[0])))
        else:
            head_dim = int(q_norm_shape[0])
            _fact(facts, "head_dim", head_dim, "tensor-shape",
                  [first.roles.get("q_norm", ""), first.roles.get("k_norm", "")])
    elif q_norm_shape or k_norm_shape:
        _missing(missing, "头维度证据",
                 "只有单侧的 q_norm/k_norm，无法确定头维度")
    elif declared.get("head_dim"):
        head_dim = int(declared["head_dim"])
        _fact(facts, "head_dim", head_dim, "declaration", ["工件自己的声明"])
    else:
        _missing(missing, "头维度的数值证据",
                 "q/k 投影的输出维 %d 只说明「头数 × 头维」的乘积；权重里没有头维度本身"
                 "（既没有 q_norm/k_norm 的形状，也没有工件声明）"
                 % (int(q_shape[0]) if q_shape else 0))
    if head_dim:
        arch.head_dim = head_dim
        q_out = int(q_shape[0]) if q_shape else 0
        k_out = int(k_shape[0]) if k_shape else 0
        v_out = int(v_shape[0]) if v_shape else 0
        if q_out % head_dim or k_out % head_dim:
            _missing(missing, "头数与头维的自洽性",
                     "q/k 投影输出维 %d/%d 不是头维 %d 的整数倍" % (q_out, k_out, head_dim))
        else:
            arch.num_attention_heads = q_out // head_dim
            arch.num_key_value_heads = k_out // head_dim
            _fact(facts, "num_attention_heads", arch.num_attention_heads, "tensor-shape",
                  [first.roles.get("query", "")])
            _fact(facts, "num_key_value_heads", arch.num_key_value_heads, "tensor-shape",
                  [first.roles.get("key", "")])
        if v_out != k_out:
            _missing(missing, "键值头的一致性",
                     "k 投影输出维 %d 与 v 投影输出维 %d 不同" % (k_out, v_out))
        if o_shape and int(o_shape[1]) != (int(q_shape[0]) if q_shape else -1):
            _missing(missing, "输出投影的一致性",
                     "o_proj 的输入维 %d 与 q 投影的输出维 %d 不同"
                     % (int(o_shape[1]), int(q_shape[0]) if q_shape else -1))
        if o_shape and arch.hidden_size and int(o_shape[0]) != arch.hidden_size:
            _missing(missing, "输出投影的一致性",
                     "o_proj 的输出维 %d 与隐藏维 %d 不同"
                     % (int(o_shape[0]), arch.hidden_size))

    # ---- 前馈 -------------------------------------------------------------
    gate_shape = first.shapes.get("gate") or ()
    up_shape = first.shapes.get("up") or ()
    down_shape = first.shapes.get("down") or ()
    if gate_shape and up_shape and down_shape:
        arch.intermediate_size = int(gate_shape[0])
        arch.activation = "silu"
        arch.mlp_bias = bool(first.biased.get("gate") or first.biased.get("up")
                             or first.biased.get("down"))
        _fact(facts, "intermediate_size", arch.intermediate_size, "tensor-shape",
              [first.roles.get("gate", "")])
        _fact(facts, "activation", arch.activation, "tensor-shape",
              [first.roles.get("gate", ""), first.roles.get("up", "")])
        if int(up_shape[0]) != arch.intermediate_size:
            _missing(missing, "前馈宽度的一致性",
                     "gate 投影输出维 %d 与 up 投影输出维 %d 不同"
                     % (arch.intermediate_size, int(up_shape[0])))
        if arch.hidden_size and int(down_shape[0]) != arch.hidden_size:
            _missing(missing, "前馈宽度的一致性",
                     "down 投影输出维 %d 与隐藏维 %d 不同"
                     % (int(down_shape[0]), arch.hidden_size))
    else:
        _missing(missing, "前馈结构证据",
                 "没有门控三件套（gate_proj / up_proj / down_proj）")

    # ---- 归一化：种类与位置 -------------------------------------------------
    norm_bias = any(entry.biased.get(role) for entry in layers.values()
                    for role in ("norm_attn", "norm_mlp"))
    arch.norm_kind = "layernorm" if norm_bias else "rmsnorm"
    _fact(facts, "norm_kind", arch.norm_kind, "tensor-shape",
          ["逐层归一化张量%s" % ("带 bias" if norm_bias else "只有 weight")])
    placement = ""
    if any("norm_attn" in entry.roles for entry in layers.values()):
        stems = set()
        for entry in layers.values():
            if "norm_attn" in entry.roles:
                stems.add(entry.roles["norm_attn"].split(".")[-2])
        placement = "post" if stems & set(_NORM_POST_ATTN) else "pre"
    declared_placement = str(declared.get("norm_placement") or "")
    if declared_placement in ("pre", "post"):
        if placement and declared_placement != placement:
            _fact(facts, "norm_placement", declared_placement, "declaration",
                  ["工件自己的声明（与张量名给出的 %s 不同，以声明为准）" % placement])
        else:
            _fact(facts, "norm_placement", declared_placement, "declaration",
                  ["工件自己的声明"])
        arch.norm_placement = declared_placement
    elif placement:
        arch.norm_placement = placement
        _fact(facts, "norm_placement", placement, "tensor-shape",
              ["逐层归一化张量的名字自己说了它在子层之前还是之后"])
    else:
        _missing(missing, "归一化位置", "逐层归一化张量的名字说不出它在子层前还是后")

    # ---- 注意力投影有没有 bias ---------------------------------------------
    arch.attention_bias = any(entry.biased.get(role) for entry in layers.values()
                               for role in ("query", "key", "value", "out"))
    _fact(facts, "attention_bias", arch.attention_bias, "tensor-shape",
          ["q/k/v/o 投影的 bias 张量"])

    # ---- MoE ---------------------------------------------------------------
    expert_ids = set()
    for name in index.tensors:
        parts = str(name).split(".")
        for position, part in enumerate(parts):
            if part == "experts" and position + 1 < len(parts) and parts[position + 1].isdigit():
                expert_ids.add(int(parts[position + 1]))
    arch.is_moe = bool(expert_ids)
    if arch.is_moe:
        arch.n_experts = len(expert_ids)
        _fact(facts, "is_moe", True, "tensor-shape",
              ["工件里有 %d 个专家张量组" % arch.n_experts])
        _missing(missing, "MoE 路由超参数",
                 "能看出是 MoE（%d 个专家），但**路由超参不在权重里**"
                 "（选几个专家、路由打分怎么归一化、容量限制……）⇒ 不猜"
                 % arch.n_experts)

    # ---- 绝对位置嵌入表 ⇒ 不是 RoPE 因果解码器 ------------------------------
    if globals_.get("position_table"):
        _missing(missing, "位置编码证据",
                 "工件带**绝对位置嵌入表**，不是 RoPE 因果解码器（位置编码方案不同）")

    # ---- 标量：RoPE 基准与归一化 ε ------------------------------------------
    for name in ("rope_theta", "rms_norm_eps", "layer_norm_eps"):
        value = declared.get(name)
        if value is None:
            arch_value = CONVENTION_DEFAULTS[name]
            _fact(facts, name, arch_value, "convention-default",
                  ["工件没有声明 %s，用的是通用约定默认" % name])
        else:
            arch_value = float(value)
            _fact(facts, name, arch_value, "declaration", ["工件自己的声明"])
        setattr(arch, name, arch_value)
    arch.norm_eps = arch.rms_norm_eps if arch.norm_kind == "rmsnorm" else arch.layer_norm_eps

    # ---- 规范化参数名 ------------------------------------------------------
    for layer_id, entry in layers.items():
        for role, source in entry.roles.items():
            role_map[source] = _canonical(role, layer_id, arch.norm_placement) + _suffix(source)
    if embed:
        role_map[embed[0][0]] = "embed_tokens" + _suffix(embed[0][0])
    if output:
        role_map[output[0][0]] = "lm_head" + _suffix(output[0][0])
    final_norm = globals_.get("final_norm") or []
    if final_norm:
        role_map[final_norm[0][0]] = "norm" + _suffix(final_norm[0][0])

    result.architecture = arch
    result.role_map = role_map
    return result
