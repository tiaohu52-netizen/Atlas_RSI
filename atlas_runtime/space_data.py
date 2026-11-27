"""atlas_runtime.space_data -- 空间这一族模块的**名册数据**装载器（不含判断、不含算术）。

为什么要有这个模块：设计 §3.2 PY-4/PY-5 规定 Python 侧不得维护名字表 / 算子表 /
角色词表，§2.5 规定角色是开放的结构模式。于是「角色长什么样、哪个 bundle 成什么场、
卡片用哪些读数、几何口径参数是多少」全部搬到 `space_roles.json` / `space_roster.json`，
Python 只按数据点名的东西取读数、点 IR 里的公式。新增一个角色或一个场 = 改 JSON。

装载纪律：
  * 文件读不到 ⇒ 抛 `SpaceDataError`（带路径），**不返回空名册**——空名册会让所有
    对象都变成「角色未覆盖」，那是把配置错误伪装成模型事实；
  * 只在第一次用到时读（惰性），模块导入没有副作用（PY-10）。
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

ROLES_FILE = "space_roles.json"
ROSTER_FILE = "space_roster.json"

_CACHE: Dict[str, Dict[str, Any]] = {}


class SpaceDataError(RuntimeError):
    """名册数据缺失或不成形：这是配置缺陷，必须显式失败，不能退成空表。"""


def _path(name: str) -> str:
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), name)


def load(name: str) -> Dict[str, Any]:
    key = name
    cached = _CACHE.get(key)
    if cached is not None:
        return cached
    path = _path(name)
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except OSError as exc:
        raise SpaceDataError("空间名册数据读不到：%s（%s）" % (path, exc)) from exc
    except ValueError as exc:
        raise SpaceDataError("空间名册数据不是合法 JSON：%s（%s）" % (path, exc)) from exc
    if not isinstance(data, dict):
        raise SpaceDataError("空间名册数据顶层不是对象：%s" % path)
    _CACHE[key] = data
    return data


def reload_data() -> None:
    """清缓存（测试换数据文件时用）。"""
    _CACHE.clear()


def roles() -> Dict[str, Any]:
    return load(ROLES_FILE)


def roster() -> Dict[str, Any]:
    return load(ROSTER_FILE)


def role_entry(role: Optional[str]) -> Optional[Dict[str, Any]]:
    """一个角色的呈现数据；名册没覆盖 ⇒ None（调用方按 missing 报告，不猜长相）。"""
    if not isinstance(role, str) or not role:
        return None
    table = roles().get("roles") or {}
    entry = table.get(role)
    return entry if isinstance(entry, dict) else None


def presentation_role(role: Optional[str]) -> Optional[str]:
    """把模式数据里的角色名映射到名册里的角色名（别名表在数据里，代码不改写名字）。"""
    if not isinstance(role, str) or not role:
        return None
    aliases = (roles().get("role_aliases") or {})
    mapped = aliases.get(role)
    return mapped if isinstance(mapped, str) else role


def unroled_entry() -> Dict[str, Any]:
    return dict(roles().get("unroled_role") or {})


def role_cn(role: Optional[str]) -> str:
    """角色的人话名；名册没覆盖时把未知写进文案（界面里不出现裸 role id）。"""
    entry = role_entry(presentation_role(role))
    if entry is not None:
        return str(entry.get("cn"))
    fallback = unroled_entry().get("cn_fallback") or "%s"
    return str(fallback) % (role if role is not None else "未知")


def patterns_dir() -> Optional[str]:
    name = roles().get("patterns_dir")
    return str(name) if isinstance(name, str) else None


def pattern_role_key() -> str:
    name = roles().get("patterns_role_key")
    return str(name) if isinstance(name, str) else "role"


def layout() -> Dict[str, Any]:
    return dict(roster().get("layout") or {})


def summary_fields() -> List[Dict[str, Any]]:
    out = roster().get("summary_fields")
    return list(out) if isinstance(out, list) else []


def contract_required_integers() -> List[str]:
    out = roster().get("contract_required_integers")
    return list(out) if isinstance(out, list) else []


def fields_roster(section: str) -> List[Dict[str, Any]]:
    bag = roster().get("fields") or {}
    out = bag.get(section)
    return list(out) if isinstance(out, list) else []


def field_section(name: str) -> Dict[str, Any]:
    bag = roster().get("fields") or {}
    out = bag.get(name)
    return dict(out) if isinstance(out, dict) else {}


def card(name: str) -> Dict[str, Any]:
    bag = roster().get("cards") or {}
    out = bag.get(name)
    return dict(out) if isinstance(out, dict) else {}


def views() -> Dict[str, Any]:
    return dict(roster().get("views") or {})


def human_numbers() -> Dict[str, Any]:
    return dict(roster().get("human_numbers") or {})


def geometry_discipline() -> Dict[str, Any]:
    return dict(roster().get("geometry_discipline") or {})


def attribution() -> Dict[str, Any]:
    return dict(roster().get("attribution") or {})


def side_labels() -> Dict[str, str]:
    out = roles().get("field_side_labels") or {}
    return {str(k): str(v) for k, v in out.items() if isinstance(v, str)}


def number(value: Any, digits: int) -> Optional[float]:
    """场景里所有数字的统一出口：None 原样传下去（缺就是缺，不写 0）。"""
    if value is None:
        return None
    return round(float(value), digits)


def optional_str(value: Any) -> Optional[str]:
    return value if isinstance(value, str) else None


def list_or_none(value: Any) -> Optional[List[Any]]:
    return list(value) if isinstance(value, (list, tuple)) else None
