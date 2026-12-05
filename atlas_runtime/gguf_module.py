"""atlas_runtime.gguf_module -- **GGUF 容器 → 可执行的因果模块**。

这一段把「只有数字的 GGUF」变成 Atlas 的一等可测模型：按容器元数据与张量名装出
一个**真能前向**的 torch 模块（参数可枚举、参数可编辑、能带 KV 缓存解码），并让
`atlas_runtime/declaration.declare` 认出它的角色（embed/attention/mlp/norm/lm_head）。

三条纪律：

  1. **名字与键属于数据**：架构元数据键、张量名 → 规范模块参数路径的映射在
     `atlas_runtime/data/gguf_module_layout.json`；Python 里没有第二套命名表。
     规范模块名沿用 `atlas_runtime/adapters/raw_weights.py` 的模块树与前向语义
     （embed_tokens / layers.N.self_attn.q_proj / layers.N.mlp.gate_proj /
     layers.N.input_layernorm / layers.N.post_attention_layernorm / norm / lm_head），
     两条装载路径共用同一套模块实现，不另起一套命名与第二份前向数学。
     家族装配按布局表的 `module` 字段分派：`llama_dense`（本文件的规范类）/
     `gpt2_conv1d` / `moe_sparse`（`atlas_runtime/gguf_families` 里的家族特有部分）。
  2. **缺失不折叠**：家族没登记、元数据事实缺失、张量缺失、载荷解不出来 ⇒
     `GGUFUnsupported`（消息以 `needs_backend:` 开头，`missing` 列出缺哪条事实）。
     不猜、不用随机权重兜底、不把未执行说成已执行。
  3. **解码按 ggml 标准**：载荷用 `atlas_runtime.gguf_quant.decode_tensor` 解（容器表
     登记的标准块布局）；解出非有限值 ⇒ 拒绝（这份载荷不是标准布局，不能当权重用）。
     轴序：ggml 的载荷是 ne[0] 最快，decode_tensor 返回的数组就是 (ne0, ne1)
     （第一轴最快）。torch 的参数形状是 (out, in) / (vocab, dim) = (ne1, ne0)
     ⇒ 转置一次即可，不必再改写形状。**例外在布局数据里声明**：融合投影
     （GPT-2 的 `c_attn` 是 Conv1D 的 (in, out)）按输出轴切成多份后再各自转置。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import data_tables, gguf_families, gguf_quant, weights

#: 布局表的名字（数据在 `atlas_runtime/data/gguf_module_layout.json`）。
LAYOUT_TABLE = "gguf_module_layout"

#: torch 模块类**按需构造**（导入期不碰 torch：重依赖只在真要用时装）。
_CLASSES: Dict[str, Any] = {}


class GGUFUnsupported(NotImplementedError):
    """**结构化拒绝**：缺哪条事实就说哪条（消息以 `needs_backend:` 开头）。

    `missing` 是缺项清单（每条有 `fact` 与 `reason`）——上层据此知道补什么
    才能走到可执行，而不是只看到一个「不支持」。
    """

    def __init__(self, missing: Any, reason: str = ""):
        self.missing = [dict(item) for item in (missing or [])]
        detail = reason or "；".join(
            "%s（%s）" % (item.get("fact", "?"), item.get("reason", ""))
            for item in self.missing)
        super().__init__("needs_backend: %s" % detail)


# --------------------------------------------------------------------- 容器
def read_container(path: str):
    """容器索引：(metadata, tensors{name:(type, dims, offset)}, data_start)。

    只解析容器，不解载荷——结构与名字的识别不依赖载荷是否合法。
    """
    metadata, tensors, data_start = weights.read_gguf_index(path)
    return dict(metadata), dict(tensors), int(data_start)


def architecture_of(metadata: Dict[str, Any]) -> str:
    """家族名来自 `general.architecture`（工件自己说的），不从文件名猜。"""
    arch = metadata.get("general.architecture")
    if not isinstance(arch, str) or not arch.strip():
        raise GGUFUnsupported([{"fact": "general.architecture",
                                "reason": "GGUF 元数据里没有 general.architecture；家族无法判定"}])
    return arch.strip()


def _table() -> Dict[str, Any]:
    return dict(data_tables.table(LAYOUT_TABLE))


def _resolve_layout(arch: str) -> Tuple[str, Dict[str, Any]]:
    """家族 → 布局；未登记的家族按数据表里的理由**结构化拒绝**。"""
    table = _table()
    arches = table.get("architectures") or {}
    entry = arches.get(arch)
    if not isinstance(entry, dict):
        known = (table.get("unsupported_families") or {}).get(arch) or {}
        reason = str(known.get("reason") or "架构 %s 未登记可执行布局" % arch)
        raise GGUFUnsupported(
            [{"fact": "架构 %s 的可执行布局" % arch, "reason": reason}],
            reason="架构 %s：%s（已登记的家族：%s）"
                   % (arch, reason, "、".join(sorted(arches)) or "（无）"))
    name = str(entry.get("layout") or "")
    layout = (table.get("layouts") or {}).get(name)
    if not isinstance(layout, dict):
        raise GGUFUnsupported([{"fact": "布局 %s" % name,
                                "reason": "布局表里没有这条布局"}])
    return name, layout


# --------------------------------------------------------------------- 事实
def _fact_sources(metadata: Dict[str, Any], layout: Dict[str, Any], arch: str):
    """架构事实 ← GGUF 元数据（每条事实带出处：工件 / 推导 / 约定默认）。

    缺的事实**不在这里判**（推导与张量形状事实可能补上同一个名字），只记 `absent`。
    """
    facts: Dict[str, Any] = {}
    sources: Dict[str, Dict[str, Any]] = {}
    absent: Dict[str, str] = {}
    defaults = (_table().get("convention_defaults") or {})
    for name, templates in (layout.get("metadata_facts") or {}).items():
        value = None
        evidence: List[str] = []
        tried: List[str] = []
        for template in templates:
            key = str(template).replace("{arch}", arch)
            tried.append(key)
            if metadata.get(key) is not None:
                value = metadata[key]
                evidence = [key]
                break
        if value is None:
            default = defaults.get(name)
            if isinstance(default, dict):
                facts[name] = default.get("value")
                sources[name] = {"source": "convention-default",
                                 "evidence": [str(default.get("why") or "")]}
                continue
            absent[name] = "GGUF 元数据里没有它（试过：%s）" % "、".join(tried)
            continue
        facts[name] = value
        sources[name] = {"source": "gguf-metadata", "evidence": evidence}
    return facts, sources, absent


def _derive_facts(layout: Dict[str, Any], facts: Dict[str, Any]):
    """从已有事实推出的事实（规则只有 copy / divide 两种，来源标 derived）。"""
    out: Dict[str, Any] = {}
    sources: Dict[str, Dict[str, Any]] = {}
    for name, rule in (layout.get("fact_derivations") or {}).items():
        if name in facts:
            continue
        origin = rule.get("from")
        names = [origin] if isinstance(origin, str) else list(origin or [])
        if not names or any(item not in facts for item in names):
            continue
        if str(rule.get("rule")) == "divide":
            if len(names) < 2 or not facts[names[1]]:
                continue
            out[name] = facts[names[0]] / facts[names[1]]
        else:
            out[name] = facts[names[0]]
        sources[name] = {"source": "derived", "evidence": list(names)}
    return out, sources


def _moe_layers(layout: Dict[str, Any], tensors: Dict[str, Any], n_layers: int) -> set:
    """稀疏层的层号是**工件事实**：前缀 + 布局表声明的路由张量存在 ⇒ 该层稀疏。"""
    marker = str(layout.get("moe_marker") or "")
    if not marker or int(n_layers) <= 0:
        return set()
    prefix = str(layout.get("layer_prefix") or "blk.{layer}.")
    return {index for index in range(int(n_layers))
            if prefix.replace("{layer}", str(index)) + marker in tensors}


def _shape_facts(tensors: Dict[str, Any], layout: Dict[str, Any],
                 facts: Dict[str, Any], moe_layers: Sequence[int] = ()):
    """词表大小与**布局表点名的**事实来自张量形状（工件自己的事实），不是猜的。"""
    out: Dict[str, Any] = {}
    sources: Dict[str, Dict[str, Any]] = {}
    spec = layout.get("vocab_source") or {}
    name = str(spec.get("tensor") or "")
    if name and name in tensors:
        dims = tensors[name][1]
        out["vocab_size"] = int(dims[int(spec.get("axis", 1))])
        sources["vocab_size"] = {"source": "tensor-shape", "evidence": [name]}
    end = layout.get("output_vocab_source") or {}
    oname = str(end.get("tensor") or "")
    if oname and oname in tensors:
        dims = tensors[oname][1]
        out["output_vocab_size"] = int(dims[int(end.get("axis", 1))])
        sources["output_vocab_size"] = {"source": "tensor-shape", "evidence": [oname]}
    for item in layout.get("shape_facts") or []:
        fact = str(item.get("fact") or "")
        if not fact or facts.get(fact) is not None:
            continue
        layer = item.get("layer", 0)
        if layer == "first_moe":
            layer = min(moe_layers) if moe_layers else None
        if layer is None:
            continue
        tname = str(item.get("tensor") or "").replace("{layer}", str(int(layer)))
        if tname in tensors:
            out[fact] = int(tensors[tname][1][int(item.get("axis", 0))])
            sources[fact] = {"source": "tensor-shape", "evidence": [tname]}
    return out, sources


# --------------------------------------------------------------------- 张量计划
def _plan(layout: Dict[str, Any], tensors: Dict[str, Any], n_layers: int,
          moe_layers: Sequence[int], n_experts: int):
    """GGUF 张量名 → 规范模块参数路径（映射表来自数据，不是代码）。

    一条映射可以是：单源单目标；`split`（一个融合张量按轴切成多个目标）；
    `expert`（按专家号展开）；`layer_kind`（只在稠密 / 稀疏层上生效）。
    """
    prefix = str(layout.get("layer_prefix") or "blk.{layer}.")
    plan: Dict[str, Dict[str, Any]] = {}
    missing: List[Dict[str, str]] = []
    for entry in layout.get("tensor_map") or []:
        sources = entry.get("sources") or ([entry["source"]] if entry.get("source") else [])
        single = str(entry.get("target") or "")
        many = [str(item) for item in (entry.get("targets") or [])]
        if not sources or (not single and not many):
            continue
        scope = list(range(int(n_layers))) if entry.get("layer") else [None]
        split = entry.get("split") or {}
        for index in scope:
            layer_kind = entry.get("layer_kind")
            if layer_kind == "moe" and index not in moe_layers:
                continue
            if layer_kind == "dense" and index in moe_layers:
                continue
            layer_id = "0" if index is None else str(index)
            head = prefix.replace("{layer}", layer_id) if entry.get("layer") else ""
            experts = list(range(int(n_experts))) if entry.get("expert") else [None]
            for expert in experts:
                def fill(text, _expert=expert):
                    text = str(text).replace("{layer}", layer_id)
                    return text.replace("{expert}", str(_expert)) if _expert is not None else text
                picked = None
                for tail in sources:
                    candidate = head + fill(tail)
                    if candidate in tensors:
                        picked = candidate
                        break
                if picked is None:
                    if not entry.get("optional"):
                        missing.append({
                            "fact": "张量 %s" % (head + fill(sources[0])),
                            "reason": "文件里没有这个张量（要装到 %s）" % fill(single or many[0])})
                    continue
                if many:
                    targets = [(fill(target), part, len(many)) for part, target in enumerate(many)]
                else:
                    targets = [(fill(single), None, None)]
                for target, part, count in targets:
                    if target in plan:
                        missing.append({"fact": "参数 %s" % target,
                                        "reason": "两个来源映射到同一个参数（%s 与 %s）"
                                                  % (plan[target]["source"], picked)})
                        continue
                    plan[target] = {"source": picked, "part": part, "count": count,
                                    "axis": int(split.get("axis", 1)),
                                    "transpose": bool(entry.get("transpose", True))}
    return plan, missing


def _head_dim(facts: Dict[str, Any], hidden: int, heads: int) -> int:
    """头维：工件声明优先；未声明（含声明为 0）时按 hidden_size // heads 推导。

    W162：旧写法 `int(facts.get("head_dim") or 0) or hidden // heads` 把「未声明」
    折成 0 再当哨兵用；这里显式区分「没声明 / 声明为零」与「声明了非零」，行为不变。
    """
    declared = facts.get("head_dim")
    derived = hidden // heads
    return derived if not declared or int(declared) == 0 else int(declared)

def _architecture(facts: Dict[str, Any], plan: Dict[str, Dict[str, Any]],
                  layout: Dict[str, Any]):
    """事实 → 规范架构对象（与裸权重路径共用同一个结构描述）。"""
    from .weight_inference import Architecture

    heads = int(facts["num_attention_heads"])
    hidden = int(facts["hidden_size"])
    head_dim = _head_dim(facts, hidden, heads)
    eps = float(facts.get("rms_norm_eps") or 1e-05)
    return Architecture(
        n_layers=int(facts["n_layers"]),
        hidden_size=hidden,
        intermediate_size=int(facts["intermediate_size"]),
        vocab_size=int(facts["vocab_size"]),
        output_vocab_size=int(facts.get("output_vocab_size") or facts["vocab_size"]),
        num_attention_heads=heads,
        num_key_value_heads=int(facts.get("num_key_value_heads") or heads),
        head_dim=head_dim,
        norm_kind=str(layout.get("norm_kind") or "rmsnorm"),
        norm_placement=str(layout.get("norm_placement") or "pre"),
        activation=str(layout.get("activation") or "silu"),
        attention_bias=False,
        mlp_bias=False,
        qk_norm=any(name.endswith("self_attn.q_norm.weight") for name in plan),
        tied_embeddings="lm_head.weight" not in plan,
        is_moe=bool(facts.get("n_experts")),
        n_experts=int(facts.get("n_experts") or 0),
        rope_theta=float(facts.get("rope_theta") or 10000.0),
        rms_norm_eps=eps,
        layer_norm_eps=float(facts.get("layer_norm_eps") or eps),
        norm_eps=eps,
    )


# --------------------------------------------------------------------- 装配
def _classes() -> Dict[str, Any]:
    """取规范模块类（与裸权重路径共用同一套实现；按需构造，导入期不碰 torch）。"""
    if _CLASSES:
        return _CLASSES
    from .adapters import raw_weights

    base = raw_weights._torch_classes()

    class GGUFCausalLM(base["RawCausalLM"]):
        """GGUF 装出来的因果模块：模块树与前向语义沿用规范模块（不是另一套）。"""

    _CLASSES["GGUFCausalLM"] = GGUFCausalLM
    return _CLASSES


def _build(kind: str, arch, facts: Dict[str, Any], moe_layers: Sequence[int], dtype):
    if kind == "gpt2_conv1d" or kind == "moe_sparse":
        return gguf_families.build(kind, arch, facts, moe_layers=moe_layers, dtype=dtype)
    if kind != "llama_dense":
        raise GGUFUnsupported([{"fact": "布局的 module 字段 %s" % kind,
                                "reason": "没有这个家族装配（可用的：llama_dense / gpt2_conv1d / moe_sparse）"}])
    return _classes()["GGUFCausalLM"](arch, dtype=None)


def _assign(model, plan, path, data_start, tensors, dtype):
    """按计划把解码出来的张量装进参数；解不出/非有限 ⇒ 结构化拒绝。"""
    import numpy as np
    import torch

    params = dict(model.named_parameters())
    decoded: Dict[str, Any] = {}
    for target in sorted(plan):
        spec = plan[target]
        param = params.get(target)
        if param is None:
            raise GGUFUnsupported([{"fact": "参数 %s" % target,
                                    "reason": "规范模块树里没有这个参数（映射表与模块树对不上）"}])
        source = str(spec["source"])
        if source not in decoded:
            decoded[source] = gguf_quant.decode_tensor(path, data_start, tensors[source])
        values = decoded[source]
        if spec.get("part") is not None:
            count, axis = int(spec["count"]), int(spec["axis"])
            if values.shape[axis] % count:
                raise GGUFUnsupported([{
                    "fact": "张量 %s 的切分" % source,
                    "reason": "轴 %d 长度 %d 不能等分成 %d 份（融合投影的布局与声明不符）"
                              % (axis, int(values.shape[axis]), count)}])
            values = np.split(values, count, axis=axis)[int(spec["part"])]
        if spec.get("transpose", True):
            values = values.T
        values = np.ascontiguousarray(values, dtype=np.float32)
        if values.shape != tuple(param.shape):
            raise GGUFUnsupported([{"fact": "张量 %s 的形状" % source,
                                    "reason": "解出来是 %s，参数要的是 %s"
                                              % (tuple(values.shape), tuple(param.shape))}])
        finite = np.isfinite(values)
        if not finite.all():
            raise GGUFUnsupported([{"fact": "张量 %s 的载荷" % source,
                                    "reason": "按容器表登记的 ggml 标准块布局解码后含 %d 个非有限值"
                                              "（这份文件的量化载荷与标准布局不一致，不能当权重用）"
                                              % int((~finite).sum())}])
        tensor = torch.from_numpy(values)
        with torch.no_grad():
            param.data = tensor if dtype is None else tensor.to(dtype)
    for name in sorted(params):
        if name in plan:
            continue
        raise GGUFUnsupported([{"fact": "参数 %s" % name,
                                "reason": "文件里没有对应的张量（会留在随机初始化 ⇒ 不能算已装配）"}])
    return model


def build_model(path: str, metadata=None, tensors=None, data_start=None, *, dtype=None):
    """GGUF → (可执行模块, 事实)。失败一律 `GGUFUnsupported`（结构化拒绝）。

    返回的事实里，每条都带出处（工件元数据 / 张量形状 / 推导 / 约定默认）。
    """
    if metadata is None or tensors is None or data_start is None:
        metadata, tensors, data_start = read_container(path)
    arch = architecture_of(metadata)
    layout_name, layout = _resolve_layout(arch)
    facts, sources, absent = _fact_sources(metadata, layout, arch)
    # 层数是布局表的 required_facts：缺了就在用前拒绝，不把 0 层当成事实
    if facts.get("n_layers") is None:
        raise GGUFUnsupported([{"fact": "n_layers",
                                "reason": absent.get("n_layers", "布局要求的必需事实没有取到")}])
    n_layers = int(facts["n_layers"])
    sparse = _moe_layers(layout, tensors, n_layers)
    shape_facts, shape_sources = _shape_facts(tensors, layout, facts, sparse)
    facts.update(shape_facts)
    sources.update(shape_sources)
    derived, derived_sources = _derive_facts(layout, facts)
    facts.update(derived)
    sources.update(derived_sources)
    missing = [{"fact": name, "reason": absent.get(name, "布局要求的必需事实没有取到")}
               for name in (layout.get("required_facts") or []) if facts.get(name) is None]
    if missing:
        raise GGUFUnsupported(missing)
    if facts.get("vocab_size") is None:
        raise GGUFUnsupported([{"fact": "vocab_size",
                                "reason": "从张量形状里取不到词表大小（没有 token_embd.weight？）"}])
    plan, missing = _plan(layout, tensors, n_layers, sparse,
                          int(facts.get("n_experts") or 0))
    if missing:
        raise GGUFUnsupported(missing)
    rope_dim = facts.get("rope_dimension_count")
    if rope_dim is not None:
        # 头维由 hidden_size / 注意力头数推导；取不到就按缺测拒绝，
        # 不能把「头维未知」说成「部分 RoPE（!= 头维 0）」。
        if facts.get("head_dim") is None:
            raise GGUFUnsupported([{"fact": "head_dim",
                                    "reason": absent.get("head_dim", "布局要求的必需事实没有取到")}])
        head_dim = int(facts["head_dim"])
        if int(rope_dim) != head_dim:
            raise GGUFUnsupported([{"fact": "rope_dimension_count",
                                    "reason": "部分 RoPE（%s != 头维 %d）本批没有实现"
                                              % (rope_dim, head_dim)}])
    mapped = {str(spec["source"]) for spec in plan.values()}
    unmapped = sorted(set(tensors) - mapped)
    policy = (layout.get("unmapped_policy") or {})
    for name in unmapped:
        for suffix, spec in policy.items():
            if name.endswith(str(suffix)):
                raise GGUFUnsupported([{"fact": "张量 %s" % name,
                                        "reason": str(spec.get("reason") or "该张量的口径本批没有实现")}])
    arch_obj = _architecture(facts, plan, layout)
    model = _build(str(layout.get("module") or "llama_dense"), arch_obj, facts, sparse, dtype)
    model = _assign(model, plan, path, data_start, tensors, dtype)
    model.config.model_type = "atlas_gguf_causal_lm"
    model.config.architectures = ["AtlasGGUFCausalLM"]
    return model, {
        "architecture": arch,
        "layout": layout_name,
        "facts": facts,
        "fact_sources": sources,
        "moe_layers": sorted(sparse),
        "tensor_plan": {target: spec["source"] for target, spec in sorted(plan.items())},
        "unmapped_tensors": unmapped,
    }


def load(path: str, **kw):
    """便捷入口：只给路径。"""
    model, facts = build_model(path, **kw)
    return model, facts
