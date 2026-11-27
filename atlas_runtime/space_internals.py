"""atlas_runtime.space_internals -- 模型**自己内部**的剖面卡片（逐层表示 / 逐头分工）。

和 `space_mounts` 同一套纪律：卡片上的每个分布量都由 `atlas.*` 公式求值（Python 只填模板），
逐层曲线的层号来自声明的结构归属，读数缺失就记 `missing`。
名字与文案模板来自 `space_roster.json` 的 `cards` 段；卡内引用其它条目时按**位置**引用
自己的数据（`plain_secondary_index`），Python 里不出现 bundle 名字面量。
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple

from . import space_data
from .space_cards import (argmax_position, axis_labels, caliber_of, collect_gaps,
                          finite_values, label_of, layer_points, number_text,
                          percent_text, row, sources_of, stats_of)
from .space_declaration import Attribution, known_number
from .space_geometry import Derived, Placer
from .space_ir import SpaceIr
from .space_values import MISSING, gap, is_number

Job = Callable[[], Optional[Dict[str, Any]]]


def internal_jobs(bundles: Dict[str, Any], decl: Dict[str, Any], attrib: Attribution,
                  placer: Placer, channel: SpaceIr, gaps: List[Dict[str, Any]]) -> List[Job]:
    jobs: List[Job] = []
    _representation(jobs, bundles, decl, attrib, placer, channel, gaps)
    _token_specificity(jobs, bundles, attrib, placer, channel, gaps)
    _head_division(jobs, bundles, attrib, placer, channel, gaps)
    return jobs


def _unit_of(b: Any, fallback: str) -> str:
    return str(getattr(b, "unit", fallback) or fallback)


# --------------------------------------------------------------------- 逐层表示
def _representation(jobs: List[Job], bundles: Dict[str, Any], decl: Dict[str, Any],
                    attrib: Attribution, placer: Placer, channel: SpaceIr,
                    gaps: List[Dict[str, Any]]) -> None:
    spec = space_data.card("representation_shape")
    key = str(spec.get("primary_bundle"))
    b = bundles.get(key)
    if b is None:
        return
    vals = finite_values(b.value)
    if not vals:
        gaps.append(gap(MISSING, key, "这条读数的有限值"))
        return
    st = stats_of(vals, _unit_of(b, "count"), "representation", placer, channel)
    series_rows = list(spec.get("series") or [])
    side: Dict[int, Derived] = {}
    for i, entry in enumerate(series_rows):
        if i == 0:
            continue                       # 第 0 条就是 primary，已经算过了
        rb = bundles.get(str(entry.get("bundle")))
        rvals = finite_values(rb.value) if rb is not None else []
        if not rvals:
            continue
        side[i] = placer.aggregate("estimator_median", rvals, _unit_of(rb, "ratio"),
                                   "representation.median[%s]" % entry.get("bundle"),
                                   estimator="ir.space.series_median")
    width = known_number(decl, str(spec.get("width_path") or ""))
    labels = axis_labels(b, "layer")
    ids, info = attrib.locate_axis_values(labels) if labels else (list(range(len(vals))), None)
    if ids is None or len(ids) != len(vals):
        ids, info = attrib.layer_positions(labels or list(range(len(vals))))
    pos = argmax_position(vals)
    top_layer = ids[pos] if (ids is not None and pos is not None) else None
    secondary = spec.get("plain_secondary_index")
    secondary_idx = int(secondary) if is_number(secondary) else None
    secondary_median = side.get(secondary_idx) if secondary_idx is not None else None

    def render() -> Optional[Dict[str, Any]]:
        if any(st[k].value is None for k in ("median", "max", "first", "last")):
            collect_gaps(gaps, st["median"], st["max"], st["first"], st["last"])
            return None
        labels_spec = spec.get("labels") or {}
        points: List[Dict[str, Any]] = []
        for entry in series_rows:
            pts = layer_points(bundles, str(entry.get("bundle")), attrib, gaps)
            if pts:
                points.append({"title": str(entry.get("title")), "unit": str(entry.get("unit")),
                               "points": pts})
        sec_txt = number_text(secondary_median.value) if secondary_median is not None \
            else number_text(None)
        if secondary_median is not None:
            collect_gaps(gaps, secondary_median)
        plain = str(spec.get("plain")) % (
            number_text(st["first"].value), number_text(st["last"].value),
            number_text(st["max"].value),
            str(top_layer) if top_layer is not None else number_text(None),
            number_text(st["median"].value),
            str(int(width)) if is_number(width) else "未知",
            sec_txt)
        nums = [
            {"label": label_of(labels_spec and spec, "first_last"),
             "value": "%s → %s" % (number_text(st["first"].value), number_text(st["last"].value))},
            {"label": label_of(spec, "max"),
             "value": "%s（第 %s 层）" % (number_text(st["max"].value),
                                          str(top_layer) if top_layer is not None else "未知")},
            row(label_of(spec, "median"), st["median"].value),
        ]
        for i, d in sorted(side.items()):
            if d.value is None:
                collect_gaps(gaps, d)
                continue
            nums.append(row(series_median_label(spec, i), d.value))
        return {"name": str(spec.get("name")), "kind": str(spec.get("kind")),
                "plain": plain, "numbers": nums, "series": points,
                "caliber": caliber_of(bundles, key),
                "source": sources_of(bundles, *[str(e.get("bundle")) for e in series_rows])}

    jobs.append(render)


def series_median_label(spec: Dict[str, Any], index: int) -> str:
    for i, entry in enumerate(list(spec.get("series") or [])):
        if i == index:
            return "%s中位" % entry.get("title")
    return "中位"


# --------------------------------------------------------------------- token 特异性
def _token_specificity(jobs: List[Job], bundles: Dict[str, Any], attrib: Attribution,
                       placer: Placer, channel: SpaceIr, gaps: List[Dict[str, Any]]) -> None:
    spec = space_data.card("token_specificity")
    key = str(spec.get("primary_bundle"))
    b = bundles.get(key)
    if b is None:
        return
    vals = finite_values(b.value)
    if not vals:
        gaps.append(gap(MISSING, key, "这条读数的有限值"))
        return
    st = stats_of(vals, _unit_of(b, "cosine"), "specificity", placer, channel)
    ckey = str(spec.get("cos_bundle"))
    cb = bundles.get(ckey)
    cvals = finite_values(cb.value) if cb is not None else []
    cst = stats_of(cvals, _unit_of(cb, "cosine"), "specificity.cos", placer, channel) \
        if cvals else None
    nkey = str(spec.get("norm_bundle"))
    nb = bundles.get(nkey)
    nvals = finite_values(nb.value) if nb is not None else []
    nst = stats_of(nvals, _unit_of(nb, "ratio"), "specificity.norm", placer, channel) \
        if nvals else None
    growth = placer.ratio(nst["last"].value, nst["first"].value, _unit_of(nb, "ratio"),
                          "specificity.growth", estimator="ir.space.norm_growth") \
        if nst is not None else None

    def render() -> Optional[Dict[str, Any]]:
        if st["first"].value is None or st["last"].value is None:
            collect_gaps(gaps, st["first"], st["last"])
            return None
        cos_first = number_text(cst["first"].value) if cst else number_text(None)
        cos_last = number_text(cst["last"].value) if cst else number_text(None)
        plain = str(spec.get("plain")) % (number_text(st["first"].value),
                                          number_text(st["last"].value), cos_first, cos_last)
        if growth is not None and growth.value is not None and nst is not None:
            plain += str(spec.get("growth_plain")) % (number_text(nst["first"].value),
                                                      number_text(nst["last"].value),
                                                      number_text(growth.value))
        elif growth is not None:
            collect_gaps(gaps, growth)
        labels = spec.get("labels") or {}
        nums = [
            {"label": label_of(spec, "first_last"),
             "value": "%s → %s" % (number_text(st["first"].value), number_text(st["last"].value))},
            {"label": label_of(spec, "cos"), "value": "%s → %s" % (cos_first, cos_last)},
            row(label_of(spec, "median"), st["median"].value),
        ]
        pts = layer_points(bundles, key, attrib, gaps)
        return {"name": str(spec.get("name")), "kind": str(spec.get("kind")),
                "plain": plain, "numbers": nums,
                "series": ([{"title": str(spec.get("series_title")), "unit": "", "points": pts}]
                           if pts else []),
                "caliber": caliber_of(bundles, key), "source": sources_of(bundles, key, ckey)}

    jobs.append(render)


# --------------------------------------------------------------------- 头的分工
def _head_division(jobs: List[Job], bundles: Dict[str, Any], attrib: Attribution,
                   placer: Placer, channel: SpaceIr, gaps: List[Dict[str, Any]]) -> None:
    spec = space_data.card("head_division")
    ekey = str(spec.get("effective_bundle"))
    eb = bundles.get(ekey)
    if eb is None:
        return
    evals = finite_values(eb.value)
    if not evals:
        gaps.append(gap(MISSING, ekey, "这条读数的有限值"))
        return
    formula = str(spec.get("median_formula") or "estimator_median")
    prof = placer.aggregate(formula, evals, _unit_of(eb, "count"), "head.profile_median",
                            estimator="ir.space.head_median")
    bkey = str(spec.get("behavior_bundle"))
    bb = bundles.get(bkey)
    bvals = finite_values(bb.value) if bb is not None else []
    beh = placer.aggregate(formula, bvals, _unit_of(bb, "count"), "head.behavior_median",
                           estimator="ir.space.head_behavior_median") if bvals else None
    rkey = str(spec.get("reach_bundle"))
    rb = bundles.get(rkey)
    reach: Optional[Derived] = None
    n_heads: Optional[int] = None
    if rb is not None:
        rows = [r for r in _rows(rb.value) if r]
        if rows:
            n_heads = len(rows[0])
            flat = [v for r in rows for v in r]
            reach = placer.aggregate(formula, flat, _unit_of(rb, "count"), "head.reach_median",
                                     estimator="ir.space.reach_median")
    skey = str(spec.get("share_bundle"))
    sb = bundles.get(skey)
    share: Optional[Derived] = None
    if sb is not None:
        flat_s = [v for r in _rows(sb.value) for v in r]
        if flat_s:
            share = placer.aggregate(str(spec.get("max_formula") or "estimator_max"), flat_s,
                                     _unit_of(sb, "share"), "head.share_max",
                                     estimator="ir.space.share_max")

    def render() -> Optional[Dict[str, Any]]:
        if prof.value is None:
            collect_gaps(gaps, prof)
            return None
        behavior_txt = number_text(beh.value) if (beh and beh.value is not None) \
            else number_text(prof.value)
        if beh is not None:
            collect_gaps(gaps, beh)
        if reach is not None:
            collect_gaps(gaps, reach)
        if share is not None:
            collect_gaps(gaps, share)
        plain = str(spec.get("plain")) % (
            len(evals), str(n_heads) if n_heads is not None else number_text(None),
            behavior_txt, number_text(prof.value),
            number_text(reach.value) if reach is not None else number_text(None),
            percent_text(share.value) if share is not None else number_text(None))
        nums = [row(label_of(spec, "behavior"), beh.value if beh else None),
                row(label_of(spec, "profile"), prof.value),
                {"label": label_of(spec, "heads"),
                 "value": str(n_heads) if n_heads is not None else number_text(None)},
                row(label_of(spec, "reach"), reach.value if reach else None),
                row(label_of(spec, "share"), share.value if share else None)]
        pts2 = layer_points(bundles, bkey, attrib, gaps)
        pts = layer_points(bundles, ekey, attrib, gaps)
        series = []
        if pts2:
            series.append({"title": str(spec.get("series_behavior")),
                           "unit": str(spec.get("series_unit")), "points": pts2})
        elif pts:
            series.append({"title": str(spec.get("series_profile")),
                           "unit": str(spec.get("series_unit")), "points": pts})
        return {"name": str(spec.get("name")), "kind": str(spec.get("kind")),
                "plain": plain, "numbers": nums, "series": series,
                "caliber": caliber_of(bundles, ekey),
                "source": sources_of(bundles, ekey, bkey, rkey, skey)}

    jobs.append(render)


def _rows(value: Any) -> List[List[float]]:
    from .space_cards import rows_of

    return rows_of(value)
