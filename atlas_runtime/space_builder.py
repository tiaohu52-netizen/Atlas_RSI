"""atlas_runtime.space_builder -- **空间构建器**：模型自己填自己

输入只有两样：
  * `declaration`（模型自述：层/模块/角色/参数量/宽度/头数/专家数）
  * `snapshot`（模型自己算出来的剖面 bundle：逐层读数/注意力/LoRA 增量/语料侧量）

输出 `SceneSpec`（几何 + 连线 + 场 + 动效脚本 + 视图），**每个量都带出处**。

**纪律**（门禁会逐条查）：
  * 几何量只来自 declaration（不猜、不写死）
  * 动效强度只来自 snapshot 的 bundle（没有就缺着，不编）
  * 换模型 ⇒ 同一份代码 ⇒ 空间自动变形（层数/宽度/MoE/参数量全变）
"""
from __future__ import annotations
from atlas_runtime.py_discipline import default, recognition

import math
import re
from typing import Any, Dict, List, Optional, Sequence


from . import ir_eval, space_data
from .space_data import role_cn
from .space_schema import (SceneSpec, color_base, geometry_of, model_summary,
                           role_order, scale_of, validate_scene)
from .space_values import is_number

# 角色的长相（颜色 / 人话 / 层内次序）来自名册数据 `space_roles.json`：本文件不再抄表
# （PY-5、设计 §2.5「长相是数据」）；明度系数也取自名册的口径参数。


def _color(role: str, t: float = 0.0) -> List[float]:
    """角色基色按层深做明度变化；名册没给系数就保持原色，不猜一个。"""
    dim = (space_data.layout().get("color") or {}).get("dim_affine") or {}
    base = color_base(role)
    a, b = dim.get("a"), dim.get("b")
    if not is_number(a) or not is_number(b):
        return base
    depth = max(0.0, min(1.0, t))
    return [round(x * max(0.0, min(1.0, float(b) + float(a) * depth)), 4) for x in base]


def _layer_blocks(decl: Dict[str, Any]) -> List[Dict[str, Any]]:
    """从声明里取"逐层模块"，兼容两种声明：
      * 结构声明（weights 路径）：decl['structure']['layers']
      * 运行声明（HF 路径）：decl['roles']（只有角色列表，没有逐层明细）⇒ 退化成"每层一个块"
    """
    st = (decl.get("structure") or {}).get("layers")
    if st:
        return st
    declared_layers = decl.get("n_layers")
    if declared_layers is None:
        return []          # 层数未声明 ⇒ 不造层；缺就是缺，不折成「0 层」的场景事实
    n_layers = int(declared_layers)
    roles = decl.get("roles") or {}
    per = []
    for i in range(n_layers):
        blocks = {}
        for role, names in roles.items():
            if role in ("embed-like", "lm_head"):
                continue
            n = len([x for x in names if x.startswith("layer%d." % i)])
            if n == 0 and len(names) and not names[0].startswith("layer"):
                n = 1
            for j in range(max(1, n) if n else 0):
                key = "%s#%d" % (role, j) if n > 1 else role
                blocks[key] = {"role": role, "params": None, "n_tensors": None}
        per.append({"index": i, "blocks": blocks, "params": None, "role_kinds": sorted({b["role"] for b in blocks.values()})})
    return per


def build_instances(decl: Dict[str, Any]) -> List[Dict[str, Any]]:
    """声明 → 空间里的实体。**每一块都是模型自己的一块**。"""
    import numpy as np
    layers = _layer_blocks(decl)
    n_layers = max(1, len(layers))
    # 每层最宽的模块数 ⇒ 横向间距
    widths = [len(L.get("blocks", {})) for L in layers] or [1]
    max_w = max(widths) or 1
    dz = 1.0 / max(1, n_layers - 1) if n_layers > 1 else 1.0
    # 参数量参照：取中位模块参数量（相对尺度）
    allp = [b["params"] for L in layers for b in L.get("blocks", {}).values() if b.get("params")]
    ref = float(np.median(allp)) if allp else 1.0
    def rank(role: str) -> int:
        value = role_order(role)
        return value if value is not None else 99

    out: List[Dict[str, Any]] = []
    for L in layers:
        li = int(L["index"])
        blocks = L.get("blocks", {})
        items = sorted(blocks.items(), key=lambda kv: (rank(blocks[kv[0]]["role"]), kv[0]))
        nb = max(1, len(items))
        dx = 1.0 / max(1, nb - 1) if nb > 1 else 0.0
        for k, (key, blk) in enumerate(items):
            role = blk["role"]
            geo = geometry_of(role)
            params = blk.get("params")
            sc = scale_of(float(params), ref) if params is not None else 0.0
            s = geo["size"]
            out.append({
                "id": "L%d.%s" % (li, key),
                "kind": geo["shape"],
                "role": role,
                "layer": li,
                "transform": {
                    "position": [round(-0.5 + k * dx, 4), 0.0, round(li * dz, 4)],
                    "scale": [round(s[0] * (0.5 + 0.9 * sc), 4),
                              round(s[1] * (0.5 + 0.9 * sc), 4),
                              round(s[2] * (0.5 + 0.9 * sc), 4)],
                },
                "style": {"color": _color(role, li / max(1, n_layers - 1)),
                           "flow": geo["flow"], "opacity": 0.92},
                "n_params": int(params) if params is not None else None,
                "provenance": {"source": ("declaration.structure.layers[%d].blocks[%s]" % (li, key)
                                           if (decl.get("structure") or {}).get("layers") else "declaration.roles"),
                               "field": "params" if params is not None else "role", "role": role},
            })
    return out


def build_residual_edges(instances: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """主干：层与层之间的信息流（残差流）——空间里的那条"脊柱"。"""
    by_layer: Dict[int, List[Dict[str, Any]]] = {}
    for it in instances:
        if it["role"] in ("embed-like", "lm_head"):
            continue
        by_layer.setdefault(int(it["layer"]), []).append(it)
    edges: List[Dict[str, Any]] = []
    for li in sorted(by_layer):
        for a in by_layer[li]:
            if li + 1 in by_layer:
                for b in by_layer[li + 1]:
                    edges.append({
                        "id": "res.L%d.%s->L%d.%s" % (li, a["id"].split(".")[-1],
                                                       li + 1, b["id"].split(".")[-1]),
                        "from": a["id"], "to": b["id"], "kind": "residual", "weight": 1.0,
                        "provenance": {"source": "declaration.layers", "field": "adjacent_layers"},
                    })
    return edges


def build_route_edges(decl: Dict[str, Any], instances: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """MoE 路由边：主干 → 专家分叉。**稠密模型这里为空 ⇒ 空间里就看不出分叉。**"""
    edges: List[Dict[str, Any]] = []
    n_exp = int((decl.get("capabilities") or {}).get("n_experts", default("n_experts")))
    if not n_exp:
        return edges
    by_layer: Dict[int, Dict[str, List[Dict[str, Any]]]] = {}
    for it in instances:
        by_layer.setdefault(int(it["layer"]), {}).setdefault(it["role"], []).append(it)
    for li, groups in sorted(by_layer.items()):
        experts = groups.get("moe-expert", [])
        routers = groups.get("moe-router", [])
        src = routers[0] if routers else None
        for j, ex in enumerate(experts):
            edges.append({
                "id": "route.L%d.e%d" % (li, j),
                "from": src["id"] if src else "L%d.moe-block" % li,
                "to": ex["id"], "kind": "route", "weight": 1.0 / max(1, len(experts)),
                "provenance": {"source": "declaration.capabilities.n_experts", "field": "n_experts"},
            })
    return edges


def build_fields(decl: Dict[str, Any], snapshot=None) -> List[Dict[str, Any]]:
    """剖面 → 场（可被前端当颜色/亮度/动画用）。

    规则：**只有 snapshot 里真的有的量才成场**；没有就缺着（前端显示"未测"而不是编）。
    """
    import numpy as np
    fields: List[Dict[str, Any]] = []
    if snapshot is None:
        return fields

    def add(key, values, kind, axis, unit, source, extra=None):
        src = snapshot.bundles.get(key)
        meta = dict((src.meta if src is not None else None) or {})
        fields.append({"id": key, "kind": kind, "axis": axis, "values": values, "unit": unit,
                       "caliber": (src.caliber.to_dict() if src is not None else {}),
                       "provenance": {"source": source, "field": key},
                       "meta": meta,
                       **(extra or {})})

    # 1) 逐层注意力段份额（若探针产出）
    for k in ("attn.seg_layer", "abl.attn_seg@A_orig", "xcheck.seg_layerbin"):
        if k in snapshot.bundles:
            v = np.asarray(snapshot.bundles[k].value, dtype=np.float64)
            if v.ndim == 2:
                add(k, v.tolist(), "per_layer_matrix", ["layer", "segment"], "share",
                    "snapshot.bundle[%s]" % k)
            break
    # 2) 参数空间（行为侧）：逐模块 ‖Δ‖/‖out‖ 等 ⇒ **归属到空间里的块**（见 _transport_field）
    #    （不按原始模块名直接落场：那些名字对不上块，引擎挂不上）
    # 3) 命中/熵（整体）
    for k, unit in (("readout.hit", "probability"), ("readout.nll", "nll"),
                    ("readout.entropy", "nat")):
        if k in snapshot.bundles:
            add(k, float(np.asarray(snapshot.bundles[k].value).mean()), "scalar", "model",
                unit, "snapshot.bundle[%s]" % k)
    # 3b) 词表自述 + 向量空间几何（模型自己的面）
    for k, kind, unit in (
            ("lexicon.vocab_size", "scalar", "count"),
            ("lexicon.chars_per_token", "scalar", "ratio"),
            ("lexicon.special_tokens", "scalar", "count"),
            ("space.embed_mean_norm", "scalar", "ratio"),
            ("space.embed_pair_cos", "scalar", "cosine"),
            ("space.embed_nn_dup", "scalar", "probability"),
            ("space.embed_eff_rank", "scalar", "count")):
        if k in snapshot.bundles:
            v = np.asarray(snapshot.bundles[k].value, dtype=np.float64).mean()
            add(k, float(v), kind, ["model"], unit, "snapshot.bundle[%s]" % k)
    if "space.embed_energy" in snapshot.bundles:
        v = np.asarray(snapshot.bundles["space.embed_energy"].value, dtype=np.float64).ravel()
        add("space.embed_energy", v.tolist(), "vector", ["dir"], "share",
            "snapshot.bundle[space.embed_energy]")
    # 4) 注意力流（逐 query → top-k key）：空间里那道"光"
    f = _attn_flow_field(snapshot)
    if f:
        fields.append(f)
    # 5) 逐层向量（波前驱动）：逐层注意力熵
    f = _per_layer_vector_field(snapshot)
    if f:
        fields.append(f)
    # 6) 参数空间（行为侧）：逐模块 ‖Δ‖/‖out‖ 与 cos(Δ, out)
    for f in (_transport_field(decl, snapshot) or []):
        fields.append(f)
    # 7) 参数空间（权重侧）：逐模块权重改动量（训练把哪些模块改动了）
    f = _param_space_field(decl, snapshot)
    if f:
        fields.append(f)
    # 8) 内部几何：逐层（表示形状 / 头的分工）—— 只有真的测过才有
    for key, unit, meaning in (
            ("inner.token_specificity", "cosine", "逐层：残差流还认不认得出是哪个 token"),
            ("inner.eff_rank", "count", "逐层：表示的有效秩（实际用了几个方向）"),
            ("inner.anisotropy", "ratio", "逐层：表示的公共方向强度"),
            ("inner.carry", "cosine", "逐层：残差携带率（进 vs 出）"),
            ("head.effective", "count", "逐层：真正不同的注意力头有几个")):
        f = _per_layer_field(snapshot, key, unit, meaning)
        if f:
            fields.append(f)
    return fields


# --------------------------------------------------------------------- 场构造

def _layer_id(label: Any) -> Optional[int]:
    """从 'model.layers.3.self_attn' 里取出层号 3。"""
    m = re.search(recognition("layer_path_short"), str(label))
    return int(m.group(1)) if m else None


def _attn_flow_field(snapshot) -> Optional[Dict[str, Any]]:
    """注意力流 → 显式边（层号 + query 槽 + key 槽 + 权重）。

    **槽坐标怎么来的**：query 是"正文内相对等分槽"（每槽 ≈ 被评测位置数/槽数 个 token）；
    key 是"相对偏移（token）"÷ 槽距 ⇒ 换算到同一套槽坐标上（负数 = 落在被评测窗口之前）。
    """
    import numpy as np
    b = snapshot.bundles.get("attnflow.edges")
    w = snapshot.bundles.get("attnflow.edge_weights")
    if b is None or w is None:
        return None
    E = np.asarray(b.value, dtype=np.float64)
    W = np.asarray(w.value, dtype=np.float64)
    if E.ndim != 3 or W.ndim != 3:
        return None
    n_layers, n_slots = E.shape[0], E.shape[1]
    k = W.shape[2]
    ax = b.axes.get("layer")
    labels = list(ax.labels) if ax is not None else []
    layer_ids = [_layer_id(x) for x in labels]
    if len(layer_ids) != n_layers or any(x is None for x in layer_ids):
        return None
    qp = snapshot.bundles.get("attnflow.query_positions")
    n_eval = int(np.asarray(qp.value).shape[1]) if qp is not None else n_slots
    spacing = (n_eval - 1) / float(n_slots - 1) if n_slots > 1 else float(max(1, n_eval))
    values: List[Dict[str, Any]] = []
    for li in range(n_layers):
        lid = int(layer_ids[li])
        for s in range(n_slots):
            for kk in range(k):
                wgt = float(W[li, s, kk])
                if not (wgt > 0):
                    continue
                off = float(E[li, s, kk])
                values.append({"layer": lid, "query": int(s),
                               "key": round(s + off / spacing, 4),
                               "weight": round(wgt, 6)})
    return {
        "id": "attnflow.edges",
        "kind": "attn_flow",
        "axis": ["layer", "query", "key"],
        "values": values,
        "unit": "share",
        "caliber": b.caliber.to_dict(),
        "provenance": {"source": "snapshot.bundle[attnflow.edges]+[attnflow.edge_weights]",
                       "field": "attnflow.edges"},
        "meta": {
            "n_slots": int(n_slots),
            "slot_unit_tokens": round(spacing, 4),
            "n_eval_positions": n_eval,
            "query_axis": "正文内相对等分槽",
            "key_axis": "槽坐标（= query 槽 + 相对偏移 token ÷ 槽距；负数 = 落在窗口之前）",
            "weight_semantics": "头均值注意力分布上的概率",
            "note": "y 轴单位 = 1 槽（≈ %.2f token）" % spacing,
        },
    }


def _per_layer_vector_field(snapshot) -> Optional[Dict[str, Any]]:
    """逐层向量场（带层号）⇒ 波前亮度。只收真的逐层读数。"""
    import numpy as np
    for key in ("attnflow.entropy_layer", "attn.entropy_layer"):
        b = snapshot.bundles.get(key)
        if b is None:
            continue
        v = np.asarray(b.value, dtype=np.float64).ravel()
        ax = b.axes.get("layer")
        labels = list(ax.labels) if ax is not None else []
        ids = [_layer_id(x) for x in labels]
        if len(ids) != len(v) or any(x is None for x in ids):
            continue
        return {
            "id": key,
            "kind": "per_layer_vector",
            "axis": ["layer"],
            "values": [round(float(x), 6) for x in v],
            "layer_ids": [int(x) for x in ids],
            "unit": b.unit,
            "caliber": b.caliber.to_dict(),
            "provenance": {"source": "snapshot.bundle[%s]" % key, "field": key},
            "meta": {"meaning": "逐层注意力熵（nats）",
                     "note": "只有带 softmax 注意力的层有读数；其余层无数据⇒不亮"},
        }
    return None


# LoRA 模块名 → 场景里的块 id（"model.layers.3.self_attn.q_proj" → "L3.attention-like"）。
# 映射是名册数据（`space_roles.json`），不是代码里的名字表。
def _lora_submodule_roles():
    pairs = space_data.load("space_roles.json")["lora_submodule_roles"]["pairs"]
    return tuple((str(key), str(role)) for key, role in pairs)


def _per_layer_field(snapshot, key: str, unit: str, meaning: str) -> Optional[Dict[str, Any]]:
    """逐层向量 → 场（带层号，引擎挂得上）。**没有这个量就不出数**。"""
    import numpy as np
    b = snapshot.bundles.get(key)
    if b is None:
        return None
    v = np.asarray(b.value, dtype=np.float64).ravel()
    ax = b.axes.get("layer")
    labels = list(ax.labels) if ax is not None else []
    ids = [_layer_id(x) for x in labels]
    if len(ids) != len(v) or any(x is None for x in ids):
        return None
    return {
        "id": key,
        "kind": "per_layer_vector",
        "axis": ["layer"],
        "values": [round(float(x), 6) for x in v],
        "layer_ids": [int(x) for x in ids],
        "unit": unit,
        "caliber": b.caliber.to_dict(),
        "provenance": {"source": "snapshot.bundle[%s]" % key, "field": key},
        "meta": {"meaning": meaning, "primary_axis": "layer"},
    }


def _param_space_field(decl: Dict[str, Any], snapshot) -> Optional[Dict[str, Any]]:
    """参数空间：逐模块权重改动量 → 汇总到空间里的块。

    口径：‖ΔW‖_F（LoRA 的 B·A 的 Frobenius 范数，实测）⇒ 训练把这个模块的权重改动了多少。
    """
    import numpy as np
    b = snapshot.bundles.get("paramspace.delta_norm")
    if b is None:
        return None
    v = np.asarray(b.value, dtype=np.float64).ravel()
    ax = b.axes.get("module")
    names = list(ax.labels) if ax is not None else []
    if len(names) != len(v):
        return None
    inst_ids = [i["id"] for i in build_instances(decl)]
    by_inst: Dict[str, float] = {}
    for nm, val in zip(names, v):
        m = re.match(recognition("layer_path_full"), str(nm))
        if not m:
            continue
        li = int(m.group(1))
        sub = m.group(2)
        role = None
        for key, r in _lora_submodule_roles():
            if sub == key or sub.startswith(key):
                role = r
                break
        if role is None:
            continue
        iid = "L%d.%s" % (li, role)
        if iid not in inst_ids:
            continue
        by_inst[iid] = by_inst.setdefault(iid, 0) + float(val)
    if not by_inst:
        return None
    order = [i for i in inst_ids if i in by_inst]
    return {
        "id": "paramspace.delta_norm",
        "kind": "per_module",
        "axis": ["module"],
        "values": [round(by_inst[i], 6) for i in order],
        "labels": order,
        "unit": "frobenius",
        "caliber": b.caliber.to_dict(),
        "provenance": {"source": "snapshot.bundle[paramspace.delta_norm]",
                       "field": "paramspace.delta_norm"},
        "meta": {"meaning": "该块内各 LoRA 模块 ‖B·A‖_F 之和（实测）",
                 "note": "训练把这个块的权重改动了多少"},
    }



def _transport_field(decl: Dict[str, Any], snapshot) -> Optional[Dict[str, Any]]:
    """参数空间（行为侧）：逐模块 ‖Δ‖/‖out‖ 与 cos(Δ, out)。

    口径来自 transport 探针（真实前向 + 槽里的 A/B 现算 Δ）；本函数只做**归属**
    （模块名 → 空间里的块），不改数值。
    """
    import numpy as np
    inst_ids = [i["id"] for i in build_instances(decl)]
    out: List[Dict[str, Any]] = []
    for key, unit, meaning, agg in (
        ("transport.slot_ratio", "ratio", "逐块 ‖Δ‖/‖out‖（训练把这个块的输出改了多少）", "max"),
        ("transport.slot_cos", "cosine", "逐块 cos(Δ, out)（改动方向与原输出是否同向）", "mean"),
    ):
        b = snapshot.bundles.get(key)
        if b is None:
            continue
        v = np.asarray(b.value, dtype=np.float64).ravel()
        if not len(v) or np.all(np.isnan(v)):
            continue   # 全 NaN 的量（没有 Δ 就没有这个量）⇒ 不进空间
        names = list(b.axes["module"].labels)
        bucket: Dict[str, List[float]] = {}
        for nm, val in zip(names, v):
            m = re.match(recognition("layer_path_leaf"), str(nm))
            if not m:
                continue
            li = int(m.group(1))
            sub = m.group(2)
            role = None
            for key2, r in _lora_submodule_roles():
                if sub == key2 or sub.startswith(key2):
                    role = r
                    break
            if role is None:
                continue
            iid = "L%d.%s" % (li, role)
            if iid not in inst_ids:
                continue
            bucket.setdefault(iid, []).append(float(val))
        if not bucket:
            continue
        order = [i for i in inst_ids if i in bucket]
        # 逐模块均值是 L2：交公式库 `estimator_mean`（PY-1）。
        vals = [(float(np.max(bucket[i])) if agg == "max"
                 else ir_eval.mean_of(bucket[i], "scalar"))
                for i in order]
        out.append({
            "id": key,
            "kind": "per_module",
            "axis": ["module"],
            "values": [round(x, 6) for x in vals],
            "labels": order,
            "unit": unit,
            "caliber": b.caliber.to_dict(),
            "provenance": {"source": "snapshot.bundle[%s]" % key, "field": key},
            "meta": {"meaning": meaning,
                     "aggregation_over_block": agg,
                     "primary_axis": "module"},
        })
    return out   # 两个量（长度 + 方向）都进空间

def _layer_points(snapshot, key: str) -> Optional[List[Dict[str, Any]]]:
    """逐层 bundle ⇒ 逐层点（给前端画曲线用）。"""
    import numpy as np
    b = snapshot.bundles.get(key)
    if b is None:
        return None
    v = np.asarray(b.value, dtype=np.float64).ravel()
    ax = b.axes.get("layer")
    labels = list(ax.labels) if ax is not None else []
    if len(labels) != len(v):
        return None
    pts = []
    for lab, val in zip(labels, v):
        lid = _layer_id(lab)
        pts.append({"label": ("第 %d 层" % lid) if lid is not None else str(lab),
                    "value": round(float(val), 6)})
    return pts


def _stat(v: np.ndarray) -> Dict[str, float]:
    import numpy as np
    v = np.asarray(v, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"n": 0, "median": float("nan"), "min": float("nan"),
                "max": float("nan"), "first": float("nan"), "last": float("nan")}
    return {"n": int(v.size), "median": float(np.median(v)), "min": float(v.min()),
            "max": float(v.max()), "first": float(v[0]), "last": float(v[-1])}


def build_timeline(decl: Dict[str, Any], fields: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """动效脚本：一次前向 = 一道波沿深度推进；每层的亮度取自实测场。"""
    n_layers = max(1, int(decl.get("n_layers") or 1))

    def _first(kind: str) -> Optional[Dict[str, Any]]:
        for f in fields:
            if f["kind"] == kind:
                return f
        return None

    wave = _first("per_layer_vector") or _first("per_layer_matrix")
    attn = _first("attn_flow")
    param = _first("per_module")
    return {
        "model": "forward_pass",
        "duration_s": 12.0,
        "depth": {"axis": "z", "n_layers": n_layers,
                  "driver": wave["id"] if wave else None},
        "attention": {"enabled": bool(attn), "driver": attn["id"] if attn else None,
                      "note": ("注意力流：逐 query→key 光带（实测）" if attn else
                               "注意力流需要 attn_flow 场（探针产出逐 query→top-k key 边）")},
        "params": {"enabled": bool(param), "driver": param["id"] if param else None},
    }


def build_views(decl: Dict[str, Any], instances: Sequence[Dict[str, Any]],
                fields: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """视图 = 几个预设机位，每个都说明"这一眼看到什么"（人话）。

    机位用**方向**表达（dir），距离由引擎按当前模型的实际尺寸算 ⇒ 换模型不用改机位。
    """
    ms = model_summary(decl)
    kinds = (decl.get("capabilities") or {}).get("layer_kinds") or {}
    kind_txt = "；".join(
        "%d 层是 %s" % (v, " + ".join(role_cn(r) for r in k.split("+")))
        for k, v in sorted(kinds.items(), key=lambda kv: -kv[1])) or "结构未知"
    moe_ids = [i["id"] for i in instances if str(i.get("role", "")).startswith("moe")]
    views = [
        {"id": "overview", "title": "整个模型",
         "what_it_says": "这是 %s：%s 层、%s 参数、宽度 %s、%s 个注意力头。"
                        "结构上 %s。"
                        "横向铺开的是层号（从浅到深），竖着的是序列："
                        "光从注意力层往回打，射到多远的过去，就是那一层回头看了多远。"
                        % (ms["name"], ms["n_layers"] if ms["n_layers"] is not None else "未知",
                           _human_params(ms["n_params"]),
                           (decl.get("capabilities") or {}).get("width") or "未知",
                           (decl.get("capabilities") or {}).get("heads") or "未知",
                           kind_txt),
         "camera": {"dir": [0.88, 0.34, 0.33]},
         "binds": [i["id"] for i in instances[:400]]},
        {"id": "depth", "title": "沿深度看下去",
         "what_it_says": "站在浅端往深处看：一层一层往后退，越深越远、越小；"
                         "雾就是深度。",
         "camera": {"dir": [0.12, 0.17, 0.98]},
         "binds": [i["id"] for i in instances[:400]]},
        {"id": "layers", "title": "一层一层看",
         "what_it_says": "正对着看：竖着的是每层里的部件（谁宽谁窄），"
                         "横着的是层号；同一层里的部件越多，这层越宽。",
         "camera": {"dir": [0.97, 0.13, 0.19]},
         "binds": [i["id"] for i in instances[:400]]},
        {"id": "moe", "title": "专家分叉处",
         "what_it_says": ("这一层把每个位置路由到少数几个专家（分叉的枝条）；"
                          "每根枝条是一个专家。" if ms["is_moe"] is True else
                          "这个模型没有专家分叉。" if ms["is_moe"] is False else
                          "声明未提供专家分叉信息。"),
         "camera": {"dir": [0.62, 0.55, 0.55]},
         "binds": moe_ids[:200] if moe_ids else [i["id"] for i in instances[:400]]},
    ]
    return views


def _f(x: float) -> str:
    """人话里的数字：NaN 显示成破折号（没有这个量就明说没有）。"""
    try:
        v = float(x)
    except Exception:
        return "—"
    if v != v:
        return "—"
    return "%.3f" % v


def _human_params(n: Optional[int]) -> str:
    if n is None:
        return "未知"
    for unit, div in (("亿", 1e8), ("万", 1e4)):
        if n >= div:
            v = n / div
            return ("%.2f %s" % (v, unit)) if unit == "亿" else ("%.0f %s" % (v, unit))
    return str(n)


def build_scene(decl: Dict[str, Any], snapshot=None) -> SceneSpec:
    """**空间构建**：声明 + 剖面 ⇒ 场景规格。

    编排层：`space_*` 模块族把几何、场与卡片上的 L2 派生量写成 IR 请求、
    由 Rust 公式求值（PY-1）；Python 只把声明里已有的读数接上端口，并如实
    带上「缺什么」的 gaps。剖面为空时场/卡片为空（缺就是缺，不编）。

    模块内其余 `build_*` 函数保留为旧的兼容入口，生产路径不再经过它们。
    """
    from . import space_declaration, space_fields, space_instances, space_views
    from .space_geometry import Placer
    from .space_internals import internal_jobs
    from .space_ir import SpaceIr
    from .space_mounts import mount_jobs

    channel = SpaceIr("ir.space.scene")
    placer = Placer(channel)
    attrib, gaps = space_declaration.build_attribution(decl)
    instances, gi = space_instances.build_instances(decl, ir=channel)
    gaps = list(gaps) + list(gi)
    route_edges, gr = space_instances.build_route_edges(decl, instances, ir=channel)
    gaps = gaps + list(gr)
    fields, gf = space_fields.build_fields(decl, snapshot, ir=channel, attribution=attrib)
    gaps = gaps + list(gf)
    timeline = space_views.build_timeline(decl, fields)
    views = space_views.build_views(decl, instances, fields, ir=channel, gaps=gaps)

    mounts: List[Dict[str, Any]] = []
    internals: List[Dict[str, Any]] = []
    if snapshot is not None:
        bundles = getattr(snapshot, "bundles", None) or {}
        jobs = mount_jobs(bundles, attrib, placer, channel, gaps)
        inner = internal_jobs(bundles, decl, attrib, placer, channel, gaps)
        channel.resolve()
        mounts = [item for item in (job() for job in jobs) if item is not None]
        internals = [item for item in (job() for job in inner) if item is not None]
    return SceneSpec(
        model=model_summary(decl),
        instances=instances,
        edges=space_instances.build_residual_edges(instances) + route_edges,
        fields=fields,
        timeline=timeline,
        views=views,
        mounts=mounts,
        internals=internals,
        gaps=gaps,
    )


def scene_to_dict(spec: SceneSpec) -> dict:
    return spec.to_dict()
