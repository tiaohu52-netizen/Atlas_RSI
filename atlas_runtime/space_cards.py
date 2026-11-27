"""atlas_runtime.space_cards -- 卡片的共用小工具（**只有取形与格式化，没有算术**）。

设计 §3.2 PY-1 把「中位/最大/均值/比值」都交给 IR（见 `space_ir` / `space_geometry`），
这里剩下的东西全部是**渲染纪律**：

  * `_number_text`：没有值就写数据声明的 dash（"这个量没测到"要看得见，不能是 0.000）；
  * `stats_of`：一组读数的分布量（中位/最大/最小 ⇒ IR；首/末 ⇒ 位置读数，不是算出来的）；
  * `layer_points`：逐层曲线点（层号来自声明的结构归属，归不到就记 missing）；
  * `Const`：一个位置读数（数组的第一个/最后一个元素）。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from . import space_data
from .space_declaration import Attribution
from .space_geometry import Derived, Placer
from .space_ir import SpaceIr
from .space_values import MISSING, gap, flatten, is_number

DIGITS = 6


def finite_values(value: Any) -> List[float]:
    return [float(v) for v in flatten(value) if is_number(v)]


def rows_of(value: Any) -> List[List[float]]:
    from .space_fields import flatten_rows

    return flatten_rows(value)


def axis_labels(b: Any, axis: str) -> List[Any]:
    axes = getattr(b, "axes", None) or {}
    entry = axes.get(axis)
    return list(getattr(entry, "labels", []) or []) if entry is not None else []


def caliber_of(bundles: Dict[str, Any], key: str) -> Dict[str, Any]:
    b = bundles.get(key)
    caliber = getattr(b, "caliber", None) if b is not None else None
    to_dict = getattr(caliber, "to_dict", None)
    return dict(to_dict()) if callable(to_dict) else {}


def sources_of(bundles: Dict[str, Any], *keys: str) -> List[str]:
    return ["snapshot.bundle[%s]" % k for k in keys if k in bundles]


def number_text(value: Optional[float]) -> str:
    """人话里的数字：没有值就写 dash（缺就明说缺，不是 0.000）。"""
    spec = space_data.human_numbers()
    if not is_number(value):
        return str(spec.get("nan_dash") or "—")
    return str(spec.get("scalar_format") or "%.3f") % float(value)


def percent_of(value: Optional[float]) -> Optional[float]:
    """把份额/比值说成百分数的**数字**（乘一个数据声明的比例尺；不是除法）。"""
    scale = space_data.human_numbers().get("percent_scale")
    if not is_number(value) or not is_number(scale):
        return None
    return float(value) * float(scale)


def percent_text(value: Optional[float]) -> str:
    return number_text(percent_of(value))


def label_of(spec: Dict[str, Any], key: str, fallback: str = "") -> str:
    labels = spec.get("labels") or {}
    value = labels.get(key)
    return str(value) if value is not None else fallback


def row(label: str, value: Optional[float], fmt: Optional[str] = None) -> Dict[str, Any]:
    text = (str(fmt) % value) if (fmt and is_number(value)) else number_text(value)
    return {"label": label, "value": text}


class Const(Derived):
    """一个**位置读数**（第一个/最后一个元素）：没有算式，只有取位。"""

    def __init__(self, value: float):
        super().__init__(None)  # type: ignore[arg-type]
        self._literal = float(value)

    @property
    def ok(self) -> bool:
        return True

    @property
    def value(self) -> Optional[float]:
        return self._literal

    @property
    def status(self) -> str:
        return "l1_position"

    def provenance(self) -> Dict[str, Any]:
        return {"source": "readout.position", "field": "first_or_last"}

    def meta(self) -> Dict[str, Any]:
        return {"value": self._literal, "provenance": self.provenance()}


def stats_of(values: Sequence[float], unit: str, what: str, placer: Placer,
             channel: SpaceIr) -> Dict[str, Derived]:
    """一组读数的分布量：中位/最大/最小 ⇒ IR 公式；首/末 ⇒ 位置读数。"""
    clean = [float(v) for v in values if is_number(v)]
    out = {"median": placer.aggregate("estimator_median", clean, unit,
                                      "%s.median" % what, estimator="ir.space.median"),
           "max": placer.aggregate("estimator_max", clean, unit, "%s.max" % what,
                                   estimator="ir.space.max"),
           "min": placer.aggregate("estimator_min", clean, unit, "%s.min" % what,
                                   estimator="ir.space.min")}
    out["first"] = Const(clean[0]) if clean else Derived(
        channel, gap_info=gap(MISSING, "%s.first" % what, "这条读数的第一个有限值"))
    out["last"] = Const(clean[-1]) if clean else Derived(
        channel, gap_info=gap(MISSING, "%s.last" % what, "这条读数的最后一个有限值"))
    return out


def collect_gaps(gaps: List[Dict[str, Any]], *derived: Derived) -> None:
    for d in derived:
        if d is None:
            continue
        if d.value is None:
            gaps.append(d.gap or gap(MISSING, "ir.derived", "IR 求值结果"))


def layer_points(bundles: Dict[str, Any], key: str, attrib: Attribution,
                 gaps: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """逐层读数 ⇒ 曲线点。层号来自声明的结构归属；归不到就记缺口并放弃这条曲线。"""
    b = bundles.get(key)
    if b is None:
        return []
    vals = finite_values(b.value)
    labels = axis_labels(b, "layer")
    ids: Optional[List[int]] = None
    info: Optional[Dict[str, Any]] = None
    if labels:
        ids, info = attrib.locate_axis_values(labels)
        if ids is None or len(ids) != len(vals):
            ids, info = attrib.layer_positions(labels)
    else:
        ids = list(range(len(vals)))
    if ids is None or len(ids) != len(vals):
        gaps.append(info or gap(MISSING, "%s.axis.layer" % key,
                                "这条逐层曲线与声明逐层的对应（标签归不到层，轴长也对不上）"))
        return []
    return [{"label": "第 %s 层" % lid, "value": round(float(v), DIGITS)} for lid, v in zip(ids, vals)]


def argmax_position(values: Sequence[float]) -> Optional[int]:
    """最大值的位置：**选择**已有元素，不产生新数值（公式库里也没有 argmax）。"""
    if not values:
        return None
    best = 0
    for i, v in enumerate(values):
        if v > values[best]:
            best = i
    return int(best)


def needed_attribution() -> str:
    return str(space_data.attribution().get("needed_when_unmatched") or "")
