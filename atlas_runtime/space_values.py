"""Read values from model-space bundles and preserve missing-value states.

Numeric payloads are flattened. Nonfinite entries are reported in the dropped count."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

#: 状态词：场景里任何"没有值"的东西都必须落在这几个词上，且带原因。
MISSING = "missing"
UNDETERMINED = "undetermined"
NEEDS_BACKEND = "needs_backend"
NEEDS_FORMULA = "needs_formula"


def gap(status: str, what: str, needed: str, **extra: Any) -> Dict[str, Any]:
    """一条「这里没有值」的记录：状态 + 缺的是什么 + 补上它需要什么。"""
    out = {"status": status, "what": what, "needed": needed}
    out.update(extra)
    return out


def is_number(x: Any) -> bool:
    """只有真正的有限数值才算「有值」；bool / None / NaN / inf 都不算。"""
    if isinstance(x, bool) or x is None:
        return False
    if not isinstance(x, (int, float)):
        return False
    return float(x) == float(x) and float(x) not in (float("inf"), float("-inf"))


def flatten(value: Any) -> List[Any]:
    """把标量 / 嵌套 list / numpy 数组摊平成 Python 标量列表（不做任何数值加工）。"""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        out: List[Any] = []
        for item in value:
            out.extend(flatten(item))
        return out
    if isinstance(value, bool):
        return [value]
    if isinstance(value, (int, float)):
        return [value]
    # numpy 数组（或任何带 tolist 的读数载体）：惰性导入，绝不在模块顶层 import。
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        return flatten(tolist())
    return [value]


def finite_values(value: Any) -> Dict[str, Any]:
    """读数 ⇒ 有限项列表 + 被剔除项数。

    返回 `{"values": [...], "n_dropped": int, "n_total": int}`；`values` 为空时
    调用方**必须**按 `gap(...)` 处理，不许把空列表当 0 聚合。
    """
    flat = flatten(value)
    kept = [float(x) for x in flat if is_number(x)]
    return {"values": kept, "n_total": len(flat), "n_dropped": len(flat) - len(kept)}


def number(value: Any) -> Optional[float]:
    """取一个标量读数；不是有限数值就返回 None（缺失）。"""
    if isinstance(value, (list, tuple)) and len(value) == 1:
        value = value[0]
    else:
        flat = flatten(value)
        if len(flat) == 1:
            value = flat[0]
    return float(value) if is_number(value) else None


def rounded(value: Any, digits: int) -> Optional[float]:
    """有值才舍入；None 原样传下去（不补 0）。"""
    n = number(value)
    return None if n is None else round(n, digits)


def sequence(values: Sequence[Any], digits: int) -> List[Optional[float]]:
    return [rounded(v, digits) for v in values]


def first_of(mapping: Dict[str, Any], keys: Sequence[str]) -> Any:
    """按顺序找第一个**存在且不为 None** 的键；全都没有 ⇒ None（缺失）。"""
    for k in keys:
        if mapping.get(k) is not None:
            return mapping[k]
    return None


def text_or(value: Any, fallback: str) -> str:
    """渲染纪律：数字形态的缺失一律显示成声明出来的文案（不是 0、不是空串）。"""
    if value is None:
        return fallback
    if isinstance(value, bool):
        return "是" if value else "否"
    return str(value)


def status_of(value: Any) -> str:
    """一个视图字段该显示的文字：有值就原样，没值就明确写「未知/声明未提供」。"""
    if value is None:
        return "未知"
    if value is True:
        return "是"
    if value is False:
        return "否"
    return str(value)
