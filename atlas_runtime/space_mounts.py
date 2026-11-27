"""atlas_runtime.space_mounts -- **挂到模型上的东西 ⇒ 模型自己的反应**（卡片）。

纪律（设计 §3.2 PY-1 / PY-5 / PY-6）：
  * 只认这个快照里真的测过的量；没测过的挂载物**不出现**（空卡片是"还没测"，不是"没有反应"）；
  * 卡片上每个数都由 `atlas.*` 公式求值（中位/最大/均值/比值），Python 只填模板；
  * 分不出"哪一类块被改得多"时，靠的是**声明给出的结构归属**（模块 ⇒ 块 ⇒ 角色），
    不是模块名里有没有某个字面量；归不到就明说归不到；
  * 分母为零 ⇒ `undetermined`，不夹 epsilon；读数全非有限 ⇒ `missing`，不折成 0。

文案模板与 bundle 名都来自 `space_roster.json` 的 `cards` 段。
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple

from . import space_data
from .space_cards import (argmax_position, axis_labels, caliber_of, collect_gaps,
                          finite_values, label_of, number_text, percent_text, row,
                          sources_of, stats_of)
from .space_declaration import Attribution
from .space_geometry import Derived, Placer
from .space_ir import SpaceIr
from .space_values import MISSING, gap, is_number

Job = Callable[[], Optional[Dict[str, Any]]]


def mount_jobs(bundles: Dict[str, Any], attrib: Attribution, placer: Placer,
               channel: SpaceIr, gaps: List[Dict[str, Any]]
               ) -> List[Job]:
    """登记所有挂载物卡片的 IR 请求，返回「求值之后渲染」的任务列表。"""
    jobs: List[Job] = []
    _adapter_slot(jobs, bundles, attrib, placer, channel, gaps)
    _delta_norm(jobs, bundles, placer, channel, gaps)
    _rows_card(jobs, bundles, placer, channel, gaps, "corpus")
    _lexicon(jobs, bundles, placer, channel, gaps)
    _vector_space(jobs, bundles, placer, channel, gaps)
    _quant_base(jobs, bundles, placer, channel, gaps)
    _joint_mount(jobs, bundles, placer, channel, gaps)
    _retention(jobs, bundles, placer, channel, gaps)
    return jobs


def _unit_of(b: Any, fallback: str) -> str:
    return str(getattr(b, "unit", fallback) or fallback)


# --------------------------------------------------------------------- 适配器（行为侧）
def _adapter_slot(jobs: List[Job], bundles: Dict[str, Any], attrib: Attribution,
                  placer: Placer, channel: SpaceIr, gaps: List[Dict[str, Any]]) -> None:
    spec = space_data.card("adapter_slot")
    key = str(spec.get("ratio_bundle"))
    b = bundles.get(key)
    if b is None:
        return
    labels = [str(x) for x in axis_labels(b, "module")]
    vals = finite_values(b.value)
    if not vals or len(labels) != len(vals):
        gaps.append(gap(MISSING, "%s.axis.module" % key,
                        "轴标签与值等长（现在 %d vs %d）⇒ 无法按声明归属分组"
                        % (len(labels), len(vals))))
        return
    unit = _unit_of(b, "ratio")
    groups: Dict[str, List[float]] = {}
    unattributed = 0
    for nm, val in zip(labels, vals):
        hit = attrib.locate(nm)
        if hit is None:
            unattributed += 1
            continue
        groups.setdefault(str(hit.get("role")), []).append(val)
    if unattributed:
        gaps.append(gap(MISSING, "adapter.attribution",
                         "%d 条模块读数归不到任何声明的块：%s"
                         % (unattributed, str(space_data.attribution().get(
                             "needed_when_unmatched") or ""))))
    median_formula = str(spec.get("median_formula") or "estimator_median")
    per_role = {role: placer.aggregate(median_formula, values, unit,
                                       "adapter.median[%s]" % role,
                                       estimator="ir.space.adapter_median")
                for role, values in sorted(groups.items())}
    top = placer.aggregate(str(spec.get("max_formula") or "estimator_max"), vals, unit,
                           "adapter.max", estimator="ir.space.adapter_max")
    top_pos = argmax_position(vals)
    top_label = labels[top_pos] if top_pos is not None and 0 <= top_pos < len(labels) else None
    cos_key = str(spec.get("cos_bundle"))
    cos_b = bundles.get(cos_key)
    cos_vals = finite_values(cos_b.value) if cos_b is not None else []
    cos_stats = stats_of(cos_vals, _unit_of(cos_b, "cosine"), "adapter.cos",
                         placer, channel) if cos_vals else None

    def render() -> Optional[Dict[str, Any]]:
        from .space_schema import role_cn

        bits: List[str] = []
        nums: List[Dict[str, Any]] = [{"label": label_of(spec, "modules", "被改的模块数"),
                                       "value": str(len(vals))}]
        for role_name, d in per_role.items():
            if d.value is None:
                gaps.append(d.gap or gap(MISSING, "adapter.median[%s]" % role_name, "IR 中位值"))
                continue
            cn = role_cn(role_name)
            bits.append("%s %s%%" % (cn, percent_text(d.value)))
            nums.append({"label": label_of(spec, "role_median") % cn,
                         "value": number_text(d.value)})
        cos_txt = ""
        if cos_stats is not None and cos_stats["min"].value is not None and \
                cos_stats["max"].value is not None:
            cos_txt = str(spec.get("cos_plain")) % (number_text(cos_stats["min"].value),
                                                    number_text(cos_stats["max"].value))
        if bits:
            plain = str(spec.get("plain")) % (len(vals), "、".join(bits),
                                              top_label if top_label is not None else "", cos_txt)
        else:
            plain = str(spec.get("unattributed_plain")) % len(vals)
        if top.value is not None:
            nums.append(row(label_of(spec, "max", "最大"), top.value))
        collect_gaps(gaps, top)
        return {"name": str(spec.get("name")), "kind": str(spec.get("kind")),
                "plain": plain, "numbers": nums, "caliber": caliber_of(bundles, key),
                "source": sources_of(bundles, key, cos_key)}

    jobs.append(render)


# --------------------------------------------------------------------- 适配器（权重侧）
def _delta_norm(jobs: List[Job], bundles: Dict[str, Any], placer: Placer,
                channel: SpaceIr, gaps: List[Dict[str, Any]]) -> None:
    spec = space_data.card("delta_norm")
    key = str(spec.get("bundle"))
    b = bundles.get(key)
    if b is None:
        return
    vals = finite_values(b.value)
    if not vals:
        gaps.append(gap(MISSING, key, "这条读数的有限值（一个都没有 ⇒ 不出卡，不折成 0）"))
        return
    st = stats_of(vals, _unit_of(b, "frobenius"), "delta", placer, channel)

    def render() -> Optional[Dict[str, Any]]:
        if st["median"].value is None or st["max"].value is None:
            collect_gaps(gaps, st["median"], st["max"])
            return None
        return {"name": str(spec.get("name")), "kind": str(spec.get("kind")),
                "plain": str(spec.get("plain")) % (number_text(st["median"].value),
                                                   number_text(st["max"].value)),
                "numbers": [row(label_of(spec, "median"), st["median"].value),
                            row(label_of(spec, "max"), st["max"].value)],
                "caliber": caliber_of(bundles, key), "source": sources_of(bundles, key)}

    jobs.append(render)


# --------------------------------------------------------------------- 外挂语料
def _rows_card(jobs: List[Job], bundles: Dict[str, Any], placer: Placer, channel: SpaceIr,
               gaps: List[Dict[str, Any]], name: str) -> None:
    """一组「每个条目一个均值」的卡（语料侧就是这个形状）。"""
    spec = space_data.card(name)
    if not spec:
        return
    aggregate = str(spec.get("aggregate") or "estimator_mean")
    taken: List[Tuple[Dict[str, Any], str, Derived]] = []
    for entry in list(spec.get("rows") or []):
        row_spec = dict(entry)
        b = bundles.get(str(row_spec.get("bundle")))
        if b is None:
            continue
        vals = finite_values(b.value)
        if not vals:
            gaps.append(gap(MISSING, str(row_spec.get("bundle")), "这条读数的有限值"))
            continue
        derived = placer.aggregate(aggregate, vals, _unit_of(b, "share"),
                                  "card[%s]" % row_spec.get("bundle"),
                                  estimator="ir.space.card_mean")
        taken.append((row_spec, str(row_spec.get("bundle")), derived))
    if not taken:
        return
    preference = [str(k) for k in (spec.get("caliber_preference") or [])]
    caliber_key = next((k for k in preference if k in bundles), taken[0][1])

    def render() -> Optional[Dict[str, Any]]:
        bits: List[str] = []
        nums: List[Dict[str, Any]] = []
        for row_spec, _key, derived in taken:
            if derived.value is None:
                collect_gaps(gaps, derived)
                continue
            fmt = str(row_spec.get("format") or "%.4f")
            bits.append("%s %s" % (row_spec.get("label"), fmt % derived.value))
            nums.append(row(str(row_spec.get("label")), derived.value, fmt))
        if not bits:
            return None
        return {"name": str(spec.get("name")), "kind": str(spec.get("kind")),
                "plain": str(spec.get("plain")) % "；".join(bits), "numbers": nums,
                "caliber": caliber_of(bundles, caliber_key),
                "source": sources_of(bundles, *[k for _s, k, _d in taken])}

    jobs.append(render)


# --------------------------------------------------------------------- 词表
def _lexicon(jobs: List[Job], bundles: Dict[str, Any], placer: Placer,
             channel: SpaceIr, gaps: List[Dict[str, Any]]) -> None:
    spec = space_data.card("lexicon")
    size_key = str(spec.get("size_bundle"))
    b = bundles.get(size_key)
    if b is None:
        return
    vals = finite_values(b.value)
    if not vals:
        return
    unit = _unit_of(b, "count")
    aggregate = str(spec.get("aggregate") or "estimator_mean")
    mean = placer.aggregate(aggregate, vals, unit, "lexicon.size",
                            estimator="ir.space.lexicon_mean")
    wan = placer.ratio(mean.value, spec.get("size_unit_scale"), unit,
                       "lexicon.size_in_wan", estimator="ir.space.lexicon_wan") \
        if mean.value is not None else mean
    cpt_key = str(spec.get("cpt_bundle"))
    cpt_b = bundles.get(cpt_key)
    cpt = None
    if cpt_b is not None and finite_values(cpt_b.value):
        cpt = placer.aggregate(aggregate, finite_values(cpt_b.value), _unit_of(cpt_b, "ratio"),
                               "lexicon.chars_per_token", estimator="ir.space.cpt_mean")

    def render() -> Optional[Dict[str, Any]]:
        if mean.value is None:
            collect_gaps(gaps, mean)
            return None
        plain = str(spec.get("plain_size")) % number_text(wan.value if wan else None)
        nums = [row(label_of(spec, "size"), mean.value, "%d")]
        if cpt is not None and cpt.value is not None:
            plain += str(spec.get("plain_cpt")) % number_text(cpt.value)
            nums.append(row(label_of(spec, "cpt"), cpt.value, "%.3f"))
        elif cpt is not None:
            collect_gaps(gaps, cpt)
        return {"name": str(spec.get("name")), "kind": str(spec.get("kind")),
                "plain": plain, "numbers": nums, "caliber": caliber_of(bundles, size_key),
                "source": sources_of(bundles, size_key, *([cpt_key] if cpt_b is not None else []))}

    jobs.append(render)


# --------------------------------------------------------------------- 向量空间
def _vector_space(jobs: List[Job], bundles: Dict[str, Any], placer: Placer,
                  channel: SpaceIr, gaps: List[Dict[str, Any]]) -> None:
    spec = space_data.card("vector_space")
    energy_key = str(spec.get("energy_bundle"))
    eb = bundles.get(energy_key)
    if eb is None:
        return
    energy = finite_values(eb.value)
    head = spec.get("energy_head_count")
    head_count = int(head) if is_number(head) else None
    share = None
    if energy and head_count is not None and head_count <= len(energy):
        share = placer.aggregate(str(spec.get("energy_sum_formula") or "estimator_sum"),
                                 energy[:head_count], _unit_of(eb, "share"),
                                 "vector.energy_head_share", estimator="ir.space.energy_sum")
    aggregate = str(spec.get("aggregate") or "estimator_mean")
    rows: List[Tuple[Dict[str, Any], str, Derived]] = []
    for entry in list(spec.get("rows") or []):
        b = bundles.get(str(entry.get("bundle")))
        if b is None:
            continue
        vals = finite_values(b.value)
        if not vals:
            continue
        rows.append((dict(entry), str(entry.get("bundle")),
                     placer.aggregate(aggregate, vals, _unit_of(b, "ratio"),
                                      "card[%s]" % entry.get("bundle"),
                                      estimator="ir.space.card_mean")))
    if share is None and not rows:
        return

    def render() -> Optional[Dict[str, Any]]:
        bits: List[str] = []
        nums: List[Dict[str, Any]] = []
        if share is not None:
            if share.value is None:
                collect_gaps(gaps, share)
            else:
                bits.append("去掉公共方向后，前 %s 个方向就占了 %s%% 的能量"
                            % (head, percent_text(share.value)))
                nums.append(row(str(spec.get("energy_label")) % head_count, share.value))
        for entry, _key, derived in rows:
            if derived.value is None:
                collect_gaps(gaps, derived)
                continue
            fmt = str(entry.get("format") or "%.4f")
            bits.append("%s %s" % (entry.get("label"), fmt % derived.value))
            nums.append(row(str(entry.get("label")), derived.value, fmt))
        if not bits:
            return None
        return {"name": str(spec.get("name")), "kind": str(spec.get("kind")),
                "plain": str(spec.get("plain")) % "；".join(bits), "numbers": nums,
                "caliber": caliber_of(bundles, energy_key),
                "source": sources_of(bundles, energy_key, *[k for _e, k, _d in rows])}

    jobs.append(render)


# --------------------------------------------------------------------- 换底座 / 联合挂载
def _quant_base(jobs: List[Job], bundles: Dict[str, Any], placer: Placer,
                channel: SpaceIr, gaps: List[Dict[str, Any]]) -> None:
    spec = space_data.card("quant_base")
    key = str(spec.get("bundle"))
    b = bundles.get(key)
    if b is None:
        return
    vals = finite_values(b.value)
    if not vals:
        return
    st = stats_of(vals, _unit_of(b, "ratio"), "quant", placer, channel)
    hits: Dict[str, Tuple[str, Derived]] = {}
    for side in ("hit_bf16", "hit_q4"):
        hk = str(spec.get(side))
        hb = bundles.get(hk)
        if hb is not None and finite_values(hb.value):
            hits[side] = (hk, placer.aggregate(str(spec.get("hit_aggregate") or "estimator_mean"),
                                               finite_values(hb.value),
                                               _unit_of(hb, "probability"),
                                               "quant.%s" % side, estimator="ir.space.hit_mean"))

    def render() -> Optional[Dict[str, Any]]:
        if st["median"].value is None or st["max"].value is None:
            collect_gaps(gaps, st["median"], st["max"])
            return None
        got = {side: d.value for side, (_k, d) in hits.items()}
        extra = ""
        nums = [row(label_of(spec, "median"), st["median"].value),
                row(label_of(spec, "max"), st["max"].value)]
        if got.get("hit_bf16") is not None and got.get("hit_q4") is not None:
            extra = str(spec.get("hit_plain")) % (number_text(got["hit_bf16"]),
                                                  number_text(got["hit_q4"]))
            nums.append(row(label_of(spec, "hit_bf16"), got["hit_bf16"]))
            nums.append(row(label_of(spec, "hit_q4"), got["hit_q4"]))
        for _side, (_hk, d) in hits.items():
            collect_gaps(gaps, d)
        return {"name": str(spec.get("name")), "kind": str(spec.get("kind")),
                "plain": str(spec.get("plain")) % (percent_text(st["median"].value),
                                                   percent_text(st["max"].value), extra),
                "numbers": nums, "caliber": caliber_of(bundles, key),
                "source": sources_of(bundles, key, *[hk for _s, (hk, _d) in hits.items()])}

    jobs.append(render)


def _joint_mount(jobs: List[Job], bundles: Dict[str, Any], placer: Placer,
                 channel: SpaceIr, gaps: List[Dict[str, Any]]) -> None:
    spec = space_data.card("joint_mount")
    ikey = str(spec.get("interaction_bundle"))
    ib = bundles.get(ikey)
    if ib is None:
        return
    ivals = finite_values(ib.value)
    if not ivals:
        return
    ist = stats_of(ivals, _unit_of(ib, "ratio"), "joint", placer, channel)
    ckey = str(spec.get("cos_bundle"))
    cb = bundles.get(ckey)
    cvals = finite_values(cb.value) if cb is not None else []
    cmed = placer.aggregate(str(spec.get("median_formula") or "estimator_median"), cvals,
                            _unit_of(cb, "cosine"), "joint.cos_median",
                            estimator="ir.space.cos_median") if cvals else None

    def render() -> Optional[Dict[str, Any]]:
        if ist["median"].value is None or ist["max"].value is None:
            collect_gaps(gaps, ist["median"], ist["max"])
            return None
        cos_txt = number_text(cmed.value) if cmed is not None else number_text(None)
        if cmed is not None:
            collect_gaps(gaps, cmed)
        plain = str(spec.get("plain")) % (cos_txt, percent_text(ist["median"].value))
        nums = []
        if cmed is not None:
            nums.append(row(label_of(spec, "cos_median"), cmed.value))
        nums.append(row(label_of(spec, "median"), ist["median"].value))
        nums.append(row(label_of(spec, "max"), ist["max"].value))
        return {"name": str(spec.get("name")), "kind": str(spec.get("kind")),
                "plain": plain, "numbers": nums, "caliber": caliber_of(bundles, ikey),
                "source": sources_of(bundles, ikey, ckey)}

    jobs.append(render)


def _retention(jobs: List[Job], bundles: Dict[str, Any], placer: Placer,
               channel: SpaceIr, gaps: List[Dict[str, Any]]) -> None:
    spec = space_data.card("quant_adapter_retention")
    qk, bk = str(spec.get("q4_bundle")), str(spec.get("bf16_bundle"))
    qb, bb = bundles.get(qk), bundles.get(bk)
    if qb is None or bb is None:
        return
    qv, bv = finite_values(qb.value), finite_values(bb.value)
    if not qv or not bv or len(qv) != len(bv):
        gaps.append(gap(MISSING, "%s/%s" % (qk, bk),
                        "两条读数等长的有限值（现在 %d vs %d）" % (len(qv), len(bv))))
        return
    unit = _unit_of(qb, "ratio")
    formula = str(spec.get("median_formula") or "estimator_median")
    qmed = placer.aggregate(formula, qv, unit, "retention.q4", estimator="ir.space.q4_median")
    bmed = placer.aggregate(formula, bv, unit, "retention.bf16", estimator="ir.space.bf16_median")
    ratio = placer.ratio(qmed.value, bmed.value, unit, "retention.ratio",
                         estimator="ir.space.retention_ratio")

    def render() -> Optional[Dict[str, Any]]:
        if qmed.value is None or bmed.value is None:
            collect_gaps(gaps, qmed, bmed)
            return None
        nums = [row(label_of(spec, "bf16"), bmed.value), row(label_of(spec, "q4"), qmed.value)]
        if ratio.value is None:
            collect_gaps(gaps, ratio)
            ratio_txt = number_text(None)
        else:
            ratio_txt = percent_text(ratio.value)
            nums.append(row(label_of(spec, "ratio"), ratio.value, "%.1f%%"))
        plain = str(spec.get("plain")) % (number_text(bmed.value), number_text(qmed.value),
                                          ratio_txt)
        return {"name": str(spec.get("name")), "kind": str(spec.get("kind")),
                "plain": plain, "numbers": nums, "caliber": caliber_of(bundles, qk),
                "source": sources_of(bundles, qk, bk)}

    jobs.append(render)
