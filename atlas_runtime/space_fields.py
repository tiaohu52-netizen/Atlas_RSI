"""atlas_runtime.space_fields -- 剖面 bundle ⇒ 空间里的场（**只有真测过的量才成场**）。

设计 §3.2 PY-1 / PY-5 / PY-6 在这里的三条落点：

1. **不在 Python 里算数**：逐块聚合（中位/均值/最大/求和）、逐层份额、槽距换算的除法，
   一律点名 `atlas.*` 公式，由 `space_ir.SpaceIr` 交给 Rust 求值；场里带的是
   L1 读数或「IR 求出的 L2 + 它的 computation 出处」。
2. **不按名字认对象**：把一条模块读数归到空间里的哪个块，只用声明给出的结构关系
   （`space_declaration.Attribution`）；归不上就记 `missing` 并写出缺哪份结构信息。
3. **缺就缺着**：bundle 不在 ⇒ 这个场根本不出现；有限值一个都没有 ⇒ 记 `missing`，
   不把空聚合折成 0，也不 `nan_to_num`。

哪些 bundle 成什么场、用什么聚合、单位叫什么，全部在 `space_roster.json` 的 `fields` 段。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import space_data
from .space_declaration import Attribution, build_attribution
from .space_geometry import Placer
from .space_ir import SpaceIr
from .space_values import MISSING, gap, flatten, is_number

DIGITS = 6
COORD_DIGITS = 4


def build_fields(decl: Dict[str, Any], snapshot: Any = None,
                 ir: Optional[SpaceIr] = None,
                 attribution: Optional[Attribution] = None
                 ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """剖面 ⇒ 场列表 + 缺口列表。`snapshot is None` ⇒ 空场（缺就是缺，不编）。"""
    if snapshot is None:
        return [], []
    bundles = getattr(snapshot, "bundles", None) or {}
    owns = ir is None
    channel = ir if ir is not None else SpaceIr("ir.space.fields")
    placer = Placer(channel)
    attrib = attribution if attribution is not None else build_attribution(decl)[0]
    instance_ids = {i for i in _instance_ids(decl)}
    fields: List[Dict[str, Any]] = []
    gaps: List[Dict[str, Any]] = []
    fields.extend(_scalar_fields(bundles, placer, channel, gaps))
    fields.extend(_vector_fields(bundles, gaps))
    matrix = _matrix_field(bundles, attrib, channel, placer, gaps)
    if matrix:
        fields.append(matrix)
    flow = _attn_flow_field(bundles, attrib, placer, channel, gaps)
    if flow:
        fields.append(flow)
    wave = _per_layer_wave(bundles, attrib, gaps)
    if wave:
        fields.append(wave)
    fields.extend(_module_fields(bundles, attrib, instance_ids, placer, channel, gaps))
    fields.extend(_per_layer_fields(bundles, attrib, gaps))
    if owns:
        channel.resolve()
    return fields, gaps


# --------------------------------------------------------------------- 名册访问
def _ids_of(decl: Dict[str, Any]) -> List[str]:
    from .space_declaration import structure_layers

    layers, _gaps = structure_layers(decl)
    out: List[str] = []
    for L in layers:
        index = int(L.get("index"))
        for key in (L.get("blocks") or {}):
            out.append("L%d.%s" % (index, key))
    return out


_instance_ids = _ids_of


def _caliber(b: Any) -> Dict[str, Any]:
    src = getattr(b, "caliber", None)
    return dict(src.to_dict()) if src is not None else {}


def _meta(b: Any) -> Dict[str, Any]:
    return dict(getattr(b, "meta", None) or {})


def _axis_labels(b: Any, axis: str) -> List[Any]:
    axes = getattr(b, "axes", None) or {}
    entry = axes.get(axis)
    return list(getattr(entry, "labels", []) or []) if entry is not None else []


def _has_axis(b: Any, axis: str) -> bool:
    axes = getattr(b, "axes", None) or {}
    return axis in axes


# --------------------------------------------------------------------- 标量场
def _scalar_fields(bundles: Dict[str, Any], placer: Placer, channel: SpaceIr,
                   gaps: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    derived: List[Tuple[Dict[str, Any], Any, Any]] = []
    for spec in space_data.fields_roster("scalars"):
        key = str(spec.get("bundle"))
        b = bundles.get(key)
        if b is None:
            continue
        vals = flatten(b.value)
        d = placer.aggregate(str(spec.get("aggregate") or "estimator_mean"), vals,
                             str(b.unit or spec.get("unit") or "scalar"),
                             what="field.mean[%s]" % key,
                             estimator="ir.space.field_mean")
        derived.append((spec, b, d))
    channel.resolve()
    for spec, b, d in derived:
        key = str(spec.get("bundle"))
        if d.value is None:
            gaps.append(d.gap or gap(MISSING, key, "这个读数的有限值"))
            continue
        out.append({"id": key, "kind": str(spec.get("kind") or "scalar"),
                    "axis": list(spec.get("axis") or "model"),
                    "values": d.value, "unit": str(spec.get("unit") or b.unit),
                    "caliber": _caliber(b), "meta": _meta(b),
                    "provenance": {"source": "snapshot.bundle[%s]" % key, "field": key,
                                   "ir": d.provenance(),
                                   "aggregation": str(spec.get("aggregate"))}})
    return out


def _vector_fields(bundles: Dict[str, Any], gaps: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for spec in space_data.fields_roster("vectors"):
        key = str(spec.get("bundle"))
        b = bundles.get(key)
        if b is None:
            continue
        vals = [float(v) for v in flatten(b.value) if is_number(v)]
        if not vals:
            gaps.append(gap(MISSING, key, "这个读数的有限值（一个都没有 ⇒ 不出场，不补 0）"))
            continue
        out.append({"id": key, "kind": str(spec.get("kind") or "vector"),
                    "axis": list(spec.get("axis") or []), "values": vals,
                    "unit": str(spec.get("unit") or b.unit), "caliber": _caliber(b),
                    "meta": _meta(b),
                    "provenance": {"source": "snapshot.bundle[%s]" % key, "field": key}})
    return out


def _matrix_field(bundles: Dict[str, Any], attrib: Attribution, placer: Placer,
                  channel: SpaceIr, gaps: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    for spec in space_data.fields_roster("matrix_candidates"):
        key = str(spec.get("bundle"))
        b = bundles.get(key)
        if b is None:
            continue
        rows = flatten_rows(b.value)
        if not rows:
            gaps.append(gap(MISSING, key, "二维读数（矩阵）的有限行"))
            return None
        return {"id": key, "kind": str(spec.get("kind")),
                "axis": list(spec.get("axis") or []), "values": rows,
                "unit": str(spec.get("unit") or b.unit), "caliber": _caliber(b),
                "meta": _meta(b),
                "provenance": {"source": "snapshot.bundle[%s]" % key, "field": key}}
    return None


def flatten_rows(value: Any) -> List[List[float]]:
    """二维读数 ⇒ 行列表（L1 读数原样搬，不做算术）。"""
    flat = flatten(value)
    if not flat:
        return []
    first = flat[0]
    if not isinstance(first, (list, tuple)):
        return [[float(first)]] if is_number(first) else []
    width = len(first)
    return [[float(x) for x in row] for row in flat
            if isinstance(row, (list, tuple)) and len(row) == width and
            all(is_number(x) for x in row)]


# --------------------------------------------------------------------- 注意力流
def _attn_flow_field(bundles: Dict[str, Any], attrib: Attribution, placer: Placer,
                     channel: SpaceIr, gaps: List[Dict[str, Any]]
                     ) -> Optional[Dict[str, Any]]:
    """注意力流 ⇒ 显式边（层 + query 槽 + key 槽 + 权重）。

    槽坐标换算需要「相对偏移 ÷ 槽距」：槽距与它的倒数都由 IR 的 `atlas.ratio` 求出，
    Python 这里只做 `query + 偏移 × 倒数` 这条坐标轴线性映射（不产生关于模型的新数）。
    """
    spec = space_data.field_section("attn_flow")
    e_key = str(spec.get("edges_bundle"))
    w_key = str(spec.get("weights_bundle"))
    e, w = bundles.get(e_key), bundles.get(w_key)
    if e is None or w is None:
        return None
    E = flatten_rows(e.value)
    W = flatten_rows(w.value)
    if not E or not W or len(E) != len(W):
        return None
    depth = len(E)
    labels = _axis_labels(e, "layer")
    layer_ids, miss = attrib.locate_axis_values(labels) if labels else (None, None)
    if miss or layer_ids is None or len(layer_ids) != depth:
        gaps.append(miss or gap(MISSING, "%s.axis.layer" % e_key,
                                 "这份边的读数与声明逐层的对应（轴标签归不到任何层）"))
        return None
    n_slots = len(W[0])
    qp = bundles.get(str(spec.get("query_positions_bundle")))
    n_eval = n_slots
    if qp is not None:
        first_row = flatten_rows(qp.value)
        if first_row:
            n_eval = len(first_row[0])
    spacing = placer.ratio(float(max(0, n_eval - 1)), float(n_slots - 1), "count",
                           "attnflow.slot_spacing", estimator="ir.space.slot_spacing")
    inverse = (placer.ratio(1.0, spacing.value, "ratio", "attnflow.slot_spacing_inverse",
                            estimator="ir.space.slot_spacing_inverse")
               if spacing.value is not None else spacing)
    channel.resolve()
    scale = inverse.value
    if scale is None:
        gaps.append(inverse.gap or gap(MISSING, "attnflow.slot_spacing", "槽距（分母为零或读数缺失）"))
        return None
    values: List[Dict[str, Any]] = []
    for li in range(depth):
        lid = int(layer_ids[li])
        for s in range(min(n_slots, len(E[li]))):
            for k in range(len(W[li][s]) if s < len(W[li]) else 0):
                wgt = float(W[li][s][k])
                if not (wgt > 0):
                    continue
                off = float(E[li][s][k])
                values.append({"layer": lid, "query": int(s),
                               "key": round(s + off * scale, COORD_DIGITS),
                               "weight": round(wgt, 6)})
    meta = dict(spec.get("meta") or {})
    meta.update({"n_slots": int(n_slots), "n_eval_positions": int(n_eval),
                 "slot_unit_tokens": spacing.value,
                 "slot_spacing_provenance": spacing.provenance(),
                 "coordinate_scale_provenance": inverse.provenance()})
    return {"id": str(spec.get("id") or e_key), "kind": str(spec.get("kind")),
            "axis": list(spec.get("axis") or []), "values": values,
            "unit": str(spec.get("unit") or e.unit), "caliber": _caliber(e),
            "meta": meta,
            "provenance": {"source": "snapshot.bundle[%s]+[%s]" % (e_key, w_key),
                           "field": e_key}}


# --------------------------------------------------------------------- 逐层场
def _per_layer_wave(bundles: Dict[str, Any], attrib: Attribution,
                    gaps: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """逐层注意力熵（波前驱动）：只收真的逐层读数。"""
    for spec in space_data.fields_roster("per_layer_candidates"):
        key = str(spec.get("bundle"))
        b = bundles.get(key)
        if b is None:
            continue
        vals = [float(v) for v in flatten(b.value) if is_number(v)]
        ids, miss = _layer_ids(b, attrib, len(vals), key)
        if miss:
            gaps.append(miss)
            continue
        return {"id": key, "kind": "per_layer_vector", "axis": ["layer"],
                "values": [round(v, DIGITS) for v in vals], "layer_ids": ids,
                "unit": b.unit, "caliber": _caliber(b),
                "provenance": {"source": "snapshot.bundle[%s]" % key, "field": key},
                "meta": {"meaning": str(spec.get("meaning")),
                         "note": str(space_data.field_section().get("per_layer_note") or
                                     "")}}
    return None


def _layer_ids(b: Any, attrib: Attribution, n: int, key: str
               ) -> Tuple[Optional[List[int]], Optional[Dict[str, Any]]]:
    labels = _axis_labels(b, "layer")
    if labels:
        ids, miss = attrib.locate_axis_values(labels)
        if miss is None and ids is not None and len(ids) == n:
            return [int(i) for i in ids], None
        positions, miss2 = attrib.layer_positions(labels)
        if miss2 is None and positions is not None and len(positions) == n:
            return [int(i) for i in positions], None
        return None, (miss or miss2 or gap(
            MISSING, "%s.axis.layer" % key,
            "这份逐层读数与声明逐层的对应（标签归不到层，轴长也对不上）"))
    positions, miss = attrib.layer_positions(list(range(n)))
    if miss is None and positions is not None:
        return [int(i) for i in positions], None
    return None, gap(MISSING, "%s.axis.layer" % key,
                     "逐层轴标签（没有标签时只能按轴位置对声明的逐层顺序，两者都对不上）")


def _per_layer_fields(bundles: Dict[str, Any], attrib: Attribution,
                      gaps: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for spec in space_data.fields_roster("per_layer_fields"):
        key = str(spec.get("bundle"))
        b = bundles.get(key)
        if b is None:
            continue
        vals = [float(v) for v in flatten(b.value) if is_number(v)]
        if not vals:
            gaps.append(gap(MISSING, key, "这个读数的有限值"))
            continue
        ids, miss = _layer_ids(b, attrib, len(vals), key)
        if miss:
            gaps.append(miss)
            continue
        out.append({"id": key, "kind": "per_layer_vector", "axis": ["layer"],
                    "values": [round(v, DIGITS) for v in vals], "layer_ids": ids,
                    "unit": str(spec.get("unit") or b.unit), "caliber": _caliber(b),
                    "provenance": {"source": "snapshot.bundle[%s]" % key, "field": key},
                    "meta": {"meaning": str(spec.get("meaning")), "primary_axis": "layer"}})
    return out


# --------------------------------------------------------------------- 逐块场
def _module_fields(bundles: Dict[str, Any], attrib: Attribution,
                   instance_ids: set, placer: Placer, channel: SpaceIr,
                   gaps: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """参数空间（行为侧 + 权重侧）：逐模块读数 ⇒ 归属到空间里的块，聚合由 IR 求。"""
    out: List[Dict[str, Any]] = []
    todo: List[Tuple[Dict[str, Any], Any, List[str], List[float]]] = []
    for spec in space_data.fields_roster("module_fields"):
        key = str(spec.get("bundle"))
        b = bundles.get(key)
        if b is None:
            continue
        labels = _axis_labels(b, "module")
        if not labels and hasattr(b, "axes") and _has_axis(b, "module"):
            labels = _axis_labels(b, "module")
        vals = flatten(b.value)
        if len(labels) != len(vals):
            gaps.append(gap(MISSING, "%s.axis.module" % key,
                            "轴标签与值的长度一致（现在对不上 ⇒ 归不到块）"))
            continue
        todo.append((spec, b, [str(x) for x in labels], [float(v) for v in vals if is_number(v)]))
    buckets: Dict[str, Dict[str, List[float]]] = {}
    plans: List[Tuple[Dict[str, Any], Any, Dict[str, Any]]] = []
    unmatched_total = 0
    for spec, b, labels, vals in todo:
        if len(labels) != len(vals):
            continue
        per: Dict[str, List[float]] = {}
        dropped = 0
        for nm, val in zip(labels, vals):
            hit = attrib.locate(nm)
            if hit is None:
                dropped += 1
                continue
            iid = str(hit["instance_id"])
            if iid not in instance_ids:
                dropped += 1
                continue
            per.setdefault(iid, []).append(float(val))
        unmatched_total += dropped
        if dropped:
            gaps.append(gap(MISSING, "%s.attribution" % spec.get("bundle"),
                            "%d 条模块读数归不到任何声明的块：%s" % (dropped, _needed())))
        buckets[str(spec.get("bundle"))] = per
        order = [i for i in _sorted_ids(instance_ids) if i in per]
        plans.append((spec, b, {"per": per, "order": order}))
    requests: Dict[str, Dict[str, Any]] = {}
    for spec, b, ctx in plans:
        key = str(spec.get("bundle"))
        requests[key] = {}
        for iid in ctx["order"]:
            requests[key][iid] = placer.aggregate(str(spec.get("aggregate")),
                                                  ctx["per"][iid],
                                                  str(spec.get("unit") or b.unit),
                                                  what="%s[%s]" % (key, iid),
                                                  estimator="ir.space.module_%s" % spec.get("aggregate"))
    channel.resolve()
    for spec, b, ctx in plans:
        key = str(spec.get("bundle"))
        got = requests.get(key) or {}
        pairs = [(iid, got[iid]) for iid in ctx["order"] if got.get(iid) is not None]
        values: List[Optional[float]] = []
        provenance: List[Dict[str, Any]] = []
        labels_out: List[str] = []
        for iid, d in pairs:
            if d.value is None:
                gaps.append(d.gap or gap(MISSING, "%s[%s]" % (key, iid), "IR 聚合值"))
                continue
            values.append(round(float(d.value), DIGITS))
            provenance.append(d.provenance())
            labels_out.append(iid)
        if not values:
            continue
        out.append({"id": key, "kind": "per_module", "axis": ["module"],
                    "values": values, "labels": labels_out,
                    "unit": str(spec.get("unit") or b.unit), "caliber": _caliber(b),
                    "provenance": {"source": "snapshot.bundle[%s]" % key, "field": key,
                                   "ir": provenance[:1]},
                    "meta": {"meaning": str(spec.get("meaning") or ""),
                             "aggregation": str(spec.get("aggregate")),
                             "primary_axis": "module",
                             "attribution": "declared_structure_membership",
                             "n_unmatched_labels": int(unmatched_total),
                             "note": str(spec.get("note") or "")}})
    return out


def _sorted_ids(instance_ids: set) -> List[str]:
    def key(iid: str) -> Tuple[int, str]:
        text = str(iid)
        body = text[1:] if text.startswith("L") else text
        head = body.split(".", 1)[0]
        return (int(head) if head.isdigit() else 0, text)
    return sorted(instance_ids, key=key)


def _needed() -> str:
    return str(space_data.attribution().get("needed_when_unmatched") or "")
