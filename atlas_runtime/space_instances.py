"""atlas_runtime.space_instances -- 声明 ⇒ 空间里的实体与连线（几何量全部有出处）。

每一块都是模型自己的一块：角色取自声明，位置/体积由 **IR 公式**归一化
（`space_geometry.Placer` ⇒ `atlas compute run`），颜色明度也是 IR 求出的因子。
Python 这里只负责**编排**：排序、组装字典、把缺口写成 `gaps`。

PY-6 的落点：块参数量没声明 ⇒ `n_params=None`、体积记 `missing`，**不是** 0 个参数的小块；
层数只有一层 ⇒ 深度间距 `undetermined`（1/(n-1) 没有定义），坐标退回数据声明的退化值，
并把「用了退化值」写进实例，而不是假装算出来了。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import space_data
from .space_declaration import structure_layers
from .space_geometry import Placer, Derived
from .space_ir import SpaceIr
from .space_schema import color_base, geometry_of, role_flag, role_order
from .space_values import MISSING, UNDETERMINED, gap, is_number

DIGITS = 4


def depth_count(decl: Dict[str, Any], layers: List[Dict[str, Any]]) -> Tuple[Optional[int], str]:
    """深度轴上有多少层：优先声明字段，其次声明里逐层结构的长度；两者都没有 ⇒ None。"""
    from .space_declaration import known_int

    declared = known_int(decl, "n_layers")
    if declared is not None:
        return declared, "declaration.n_layers"
    if layers:
        return len(layers), "declaration.structure.layers(length)"
    return None, "unknown"


def _sort_key(role: Any, key: str) -> Tuple[int, int, str]:
    order = role_order(role)
    if order is None:
        return (1, 0, key)
    return (0, order, key)


def build_instances(decl: Dict[str, Any], ir: Optional[SpaceIr] = None
                    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """声明 ⇒ 实体列表 + 缺口列表。**每一块都是模型自己的一块**。"""
    owns = ir is None
    channel = ir if ir is not None else SpaceIr("ir.space.instances")
    placer = Placer(channel)
    layers, gaps = structure_layers(decl)
    total, source = depth_count(decl, layers)
    params_seen = [float(b["params"]) for L in layers for b in (L.get("blocks") or {}).values()
                   if is_number(b.get("params"))]
    reference = placer.reference_volume(params_seen)
    dims: Dict[str, Derived] = {}
    # 逐层：深度分数（同一个层号只问一次）
    for L in layers:
        index = int(L.get("index"))
        dims["depth:%d" % index] = placer.depth(index, total)
    out: List[Dict[str, Any]] = []
    plan: List[Tuple[int, str, Dict[str, Any], Derived]] = []
    for L in layers:
        index = int(L.get("index"))
        blocks = L.get("blocks") or {}
        items = sorted(blocks.items(), key=lambda kv: _sort_key(kv[1].get("role"), kv[0]))
        for k, (key, blk) in enumerate(items):
            role = blk.get("role")
            geo = geometry_of(role)
            params = blk.get("params")
            params = float(params) if is_number(params) else None
            depth = dims["depth:%d" % index]
            lateral = placer.lateral(k, len(items))
            volume = placer.volume(params, reference.value) if params is not None else Derived(
                channel, gap_info=gap(MISSING, "block.params[L%d.%s]" % (index, key),
                                      "该块的参数量（声明没给 ⇒ 体积未知，不编成最小的块）"))
            plan.append((index, key, {"role": role, "geo": geo, "params": params,
                                      "lateral": lateral, "volume": volume,
                                      "depth": depth}, blk))
    channel.resolve()
    out: List[Dict[str, Any]] = []
    for index, key, ctx, blk in plan:
        depth = ctx["depth"]
        lateral = ctx["lateral"]
        volume = ctx["volume"]
        dkey = "dim:%d" % index
        if dkey not in dims:
            dims[dkey] = placer.dim(depth)
        dim = dims[dkey]
    channel.resolve()
    for index, key, ctx, blk in plan:
        depth = ctx["depth"]
        lateral = ctx["lateral"]
        volume = ctx["volume"]
        dim = dims["dim:%d" % index]
        role = ctx["role"]
        geo = ctx["geo"]
        params = ctx["params"]
        z = depth.coordinate(DIGITS)
        x = lateral.coordinate(DIGITS)
        factor = dim.value
        color = [round(float(c) * float(factor), DIGITS) for c in color_base(role)] \
            if is_number(factor) and color_base(role) else color_base(role)
        scale_factor = volume.value
        base = [float(s) for s in (geo.get("size") or [])]
        # 边长 = 名册里的基尺寸 × IR 求出的体积因子（a/b 仿射已经在 `Placer.volume` 里由
        # `atlas.affine` 算完；这里只剩逐通道乘法，是渲染缩放，不是关于模型的新数）
        scale = [round(float(s) * float(scale_factor), DIGITS) for s in base] \
            if is_number(scale_factor) and base else [None, None, None]
        instance = {
            "id": "L%d.%s" % (index, key),
            "kind": geo.get("shape"),
            "role": role,
            "layer": index,
            "transform": {
                "position": [x, 0.0, z],
                "scale": scale,
            },
            "style": {"color": color, "flow": geo.get("flow"),
                      "opacity": space_data.layout().get("color", {}).get("opacity")},
            "n_params": int(params) if params is not None else None,
            "provenance": {
                "source": _provenance_source(decl, index, key),
                "field": "params" if params is not None else "role",
                "role": role,
            },
            "geometry_status": geo.get("status"),
            "role_status": _role_status(role),
            "ir_geometry": {"depth": depth.meta(), "lateral": lateral.meta(),
                            "volume": volume.meta(), "dim": dim.meta()},
        }
        used = [d for d in (depth, lateral, volume, dim) if d.used_fallback]
        if used:
            instance["degenerate_axes"] = [d.gap or {} for d in used]
        if geo.get("status") == MISSING:
            gaps.append(gap(MISSING, "role.geometry[L%d.%s]" % (index, key), str(geo.get("needed"))))
        for derived in (depth, lateral, volume, dim, reference):
            if derived.value is None and derived.gap:
                gaps.append(derived.gap)
        out.append(instance)
    if owns:
        channel.resolve()
    return out, gaps


def _role_status(role: Any) -> Dict[str, Any]:
    from .space_declaration import role_status

    return role_status(role if isinstance(role, str) else None)


def _provenance_source(decl: Dict[str, Any], index: int, key: str) -> str:
    if (decl.get("structure") or {}).get("layers"):
        return "declaration.structure.layers[%d].blocks[%s]" % (index, key)
    return "declaration.roles"


def build_residual_edges(instances: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """主干：层与层之间的信息流（残差流）——空间里的那条"脊柱"。

    谁算在脊柱里由数据（角色名册的 `spine`）说，不在代码里按角色名挑。
    """
    by_layer: Dict[int, List[Dict[str, Any]]] = {}
    for it in instances:
        if role_flag(it.get("role"), "spine") is False:
            continue
        by_layer.setdefault(int(it["layer"]), []).append(it)
    weight = (space_data.layout() or {}).get("residual_weight")
    edges: List[Dict[str, Any]] = []
    for li in sorted(by_layer):
        nxt = by_layer.get(li + 1)
        if not nxt:
            continue
        for a in by_layer[li]:
            for b in nxt:
                edges.append({
                    "id": "res.%s->%s" % (a["id"], b["id"]),
                    "from": a["id"], "to": b["id"], "kind": "residual",
                    "weight": float(weight) if is_number(weight) else None,
                    "provenance": {"source": "declaration.structure.layers",
                                   "field": "adjacent_layers"},
                })
    return edges


def build_route_edges(decl: Dict[str, Any], instances: Sequence[Dict[str, Any]],
                      ir: Optional[SpaceIr] = None
                      ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """MoE 路由边：分流器 → 每一根专家枝条。**分叉的端点必须真是场景里的实例**。

    与旧写法的两点区别：
      * 不再用 `startswith("moe")` 之类的名字判断哪一端是专家/路由——那由角色名册的
        `route` 字段（数据）说；
      * 没有分叉实例时不编一个不存在的端点（旧代码会写出 `L7.moe-block` 这种可能不存在
        的 id），而是把这条分叉记成缺口：几何上看不出的分叉就是没有声明到的分叉。
    """
    owns = ir is None
    channel = ir if ir is not None else SpaceIr("ir.space.routes")
    placer = Placer(channel)
    targets: List[Dict[str, Any]] = []
    sources: Dict[int, List[Dict[str, Any]]] = {}
    fallbacks: Dict[int, List[Dict[str, Any]]] = {}
    by_layer: Dict[int, List[Dict[str, Any]]] = {}
    _ROUTE_PLAN = {"target": (False, targets), "source": (True, sources),
                   "fallback_source": (True, fallbacks)}
    for it in instances:
        by_layer.setdefault(int(it["layer"]), []).append(it)
        route = role_flag(it.get("role"), "route")
        # 路由 ⇒ (是否按层分组, 归宿) 查表，不是 name-dispatch 链（PY-4）。
        plan = _ROUTE_PLAN.get(route)
        if plan is not None:
            grouped, bucket = plan
            if grouped:
                bucket.setdefault(int(it["layer"]), []).append(it)
            else:
                bucket.append(it)
    gaps: List[Dict[str, Any]] = []
    edges: List[Dict[str, Any]] = []
    if not targets:
        return edges, gaps
    requests: Dict[int, Derived] = {}
    per_layer: Dict[int, List[Dict[str, Any]]] = {}
    for it in targets:
        per_layer.setdefault(int(it["layer"]), []).append(it)
    for li, experts in sorted(per_layer.items()):
        src = (sources.get(li) or [None])[0]
        hub = (fallbacks.get(li) or [None])[0]
        if src is None and hub is None:
            gaps.append(gap(MISSING, "route.source[L%d]" % li,
                            "这一层有 %d 个专家块，但声明里没有分流器/枢纽块 ⇒ "
                            "分叉画不出来（缺的是路由结构，不是把专家随便挂到某个块上）" % len(experts)))
            continue
        requests[li] = placer.ratio(1.0, float(len(experts)), "count",
                                    "route.weight[L%d]" % li, estimator="ir.space.route_share")
    channel.resolve()
    for li, experts in sorted(per_layer.items()):
        weight_ref = requests.get(li)
        weight = weight_ref.value if weight_ref is not None else None
        if weight is None and weight_ref is not None and weight_ref.gap:
            gaps.append(weight_ref.gap)
        src = (sources.get(li) or [None])[0] or (fallbacks.get(li) or [None])[0]
        for j, ex in enumerate(experts):
            edges.append({
                "id": "route.%s.e%d" % (src["id"], j),
                "from": src["id"], "to": ex["id"], "kind": "route",
                "weight": weight,
                "provenance": {"source": "declaration.structure.layers",
                               "field": "route_roles",
                               "ir": (weight_ref.provenance() if weight_ref else None)},
            })
    declared = _declared_experts(decl)
    if declared is not None and declared != len(per_layer[max(per_layer)]):
        gaps.append(gap(UNDETERMINED, "capabilities.n_experts",
                        "声明说专家数是 %s，结构里逐层出现的专家块数是 %s ⇒ 两个来源不一致，"
                        "以结构为准并记下分歧" % (declared, len(per_layer[max(per_layer)]))))
    if owns:
        channel.resolve()
    return edges, gaps


def _declared_experts(decl: Dict[str, Any]) -> Optional[int]:
    from .space_declaration import known_int

    return known_int(decl, "capabilities.n_experts")
