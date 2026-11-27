"""atlas_runtime.space_schema -- 「模型空间」的权威规格（**唯一事实源**）

这个文件定义**模型空间**（Model Space）是什么：
一个模型进来 ⇒ 它**自己声明自己** ⇒ 空间按声明长出来 ⇒ 它在空间里**计算自己** ⇒ 空间把计算过程演出来。

**核心纪律（写进规格，因为它是这个组件的全部价值）**
  1. **空间是 (声明, 剖面) 的函数**：几何与动效的数据**只能**来自
     `declaration.json`（结构）与 snapshot 的 bundle（剖面）。
  2. **禁止手绘**：任何几何量（位置、尺寸、颜色、连线）都必须能报出来源字段
     ⇒ 每个空间实例带 `provenance`；门禁逐实例核对。
  3. **换模型零改代码**：不同规模/深度/宽度/MoE/混合 的模型 ⇒ 同一份代码 ⇒ 空间自动变形。
  4. **不绑任务**：空间里出现的是"模型在做什么"，不是"这个任务怎么样"。
  5. **缺失不折叠**（设计 §3.2 PY-6）：声明里没有的字段就是 `None`，并且逐条落进
     `spec.gaps`（缺的是哪个字段、补上它需要什么）。`atlas.scene/1` 把 `model.n_params` /
     `model.n_layers` / `timeline.depth.n_layers` 定成**非空整数**
     （`crates/atlas-core/src/scene.rs`），所以声明缺失时场景不是契约有效的——
     `validate_scene` 会点名这件事。契约表达不了未知，这是契约的缺口；用 0 把它填平才是错。
  6. **长相是数据**（§2.5 / PY-4 / PY-5）：角色 ⇒ 几何/颜色/人话/层内次序全部来自
     `space_roles.json`；本文件不出现任何模型内部名字字面量，也没有算子表。

**坐标系（语义固定，尺度由声明决定）**
  * z = 深度 = 层号（0 .. L-1）      ⇒ 层多的模型是一栋更深的楼
  * x = 宽度 = 该层的模块横向排布     ⇒ 宽的模型横向铺得更开
  * y = 序列 = token 位置（0 .. T-1） ⇒ 序列在空间里是一条条通道
  * 体积 = 该模块参数量（**比值**由 IR 公式求出；立方根映射见 `space_geometry` 的缺口记录）
  * 几何 = 角色（名册没覆盖的角色仍进入空间，但记 `role_status=missing`）

**场景规格（SceneSpec）的形状**
  {
    "schema": schema_id("scene"),
    "model": {...声明摘要...}, "gaps": [...缺失声明...],
    "instances": [ {id, kind, role, transform{position,scale}, style{...}, provenance{...}} ],
    "edges":    [ {id, from, to, kind, weight, provenance} ],
    "fields":   [ {id, kind, axis, values, unit, caliber, provenance} ],
    "timeline": {...动效脚本...},
    "views":    [ {id, title, what_it_says, camera, binds:[instance/edge/field ids]} ],
  }
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from . import space_data
from .contract.generated import schema_id
from .space_declaration import decl_value
from .space_values import MISSING, gap, is_number

SCENE_SCHEMA = schema_id("scene")


# --------------------------------------------------------------------- 角色 → 几何
# 每个角色一种"长相"。这是空间唯一的"语义层"，不含任何模型专属记号：
# 长相本身写在 `space_roles.json` 里（新增角色 = 新增一条数据，不改这份代码）。
# **一层 = 一块薄板**：深度方向压薄，否则 64 层会排成一根针（比例失真到没法看）。
# 角色之间的差别体现在板上的**足迹形状**（宽扁 / 细长 / 圆环 / 分叉），不在厚度。
def geometry_of(role: Optional[str]) -> Dict[str, Any]:
    """角色的长相。**数据里没有 ⇒ 明确报 missing**，不退回一个看不出来的默认方块。"""
    entry = space_data.role_entry(space_data.presentation_role(role))
    if entry is not None:
        geo = dict(entry.get("geometry") or {})
        geo["status"] = "roled"
        geo["role"] = role
        return geo
    unroled = space_data.unroled_entry()
    geo = dict(unroled.get("geometry") or {})
    geo["status"] = MISSING
    geo["role"] = role
    geo["needed"] = unroled.get("needed")
    return geo


def role_order(role: Optional[str]) -> Optional[int]:
    """角色在层内的横向次序（数据给的序；没有 ⇒ None，排在后面）。"""
    entry = space_data.role_entry(space_data.presentation_role(role))
    order = entry.get("order") if entry is not None else None
    return int(order) if is_number(order) else None


def role_flag(role: Optional[str], flag: str) -> Any:
    """角色的一条结构性质（在不在逐层脊柱里 / 在分叉里扮演哪一端）——来自数据。"""
    entry = space_data.role_entry(space_data.presentation_role(role))
    if entry is None:
        return space_data.unroled_entry().get(flag)
    return entry.get(flag)


def color_base(role: Optional[str]) -> List[float]:
    entry = space_data.role_entry(space_data.presentation_role(role))
    if entry is not None:
        return [float(c) for c in (entry.get("color") or [])]
    return [float(c) for c in (space_data.unroled_entry().get("color") or [])]


# --------------------------------------------------------------------- 尺度映射
def scale_of(n_params: Optional[float], reference: Optional[float]) -> Optional[float]:
    """参数量 ⇒ 相对体积**比值**（`atlas.ratio` 由 Rust 求值；Python 不做除法）。

    立方根（渲染体积 ∝ 参数量）当前公式库表达不了：设计 §2.1 把 `pow` 列为缺失算子，
    所以这里返回的是**线性比值**，缺口由 `space_geometry.Placer.volume()` 逐实例记录。
    缺参数量、缺参照或参照为零 ⇒ `None`（不是 0）。
    """
    from .space_geometry import Placer
    from .space_ir import SpaceIr

    if not is_number(n_params) or not is_number(reference) or float(reference) == 0.0:
        return None
    ir = SpaceIr("ir.space.scale")
    derived = Placer(ir).volume(float(n_params), float(reference))
    ir.resolve()
    return derived.value


def spacing_for(n_modules: Optional[int], n_layers: Optional[int]) -> Dict[str, Any]:
    """层间距 / 模块间距（随规模自适应）；退化与缺失都如实写状态，不补 1、不补 0。"""
    from .space_geometry import Placer
    from .space_ir import SpaceIr

    ir = SpaceIr("ir.space.spacing")
    placer = Placer(ir)
    depth = placer.depth(1, n_layers)
    lateral = placer.lateral(1, n_modules if n_modules is not None else 0)
    ir.resolve()
    return {"dz": depth.value, "dx": lateral.value,
            "dz_status": depth.status, "dx_status": lateral.status,
            "gap_depth": depth.gap, "gap_lateral": lateral.gap}


# --------------------------------------------------------------------- 场景规格
@dataclass
class SceneSpec:
    """空间规格：前端只消费它，前端不含任何模型知识。"""
    model: Dict[str, Any] = field(default_factory=dict)
    instances: List[Dict[str, Any]] = field(default_factory=list)
    edges: List[Dict[str, Any]] = field(default_factory=list)
    fields: List[Dict[str, Any]] = field(default_factory=list)
    timeline: Dict[str, Any] = field(default_factory=dict)
    views: List[Dict[str, Any]] = field(default_factory=list)
    #: 挂到模型上的东西 ⇒ 模型自己的反应（人话 + 口径 + 出处）
    mounts: List[Dict[str, Any]] = field(default_factory=list)
    #: 模型**自己内部**的剖面（逐层表示 / 逐头分工）⇒ 人话 + 逐层曲线
    internals: List[Dict[str, Any]] = field(default_factory=list)
    #: 声明 / 剖面 / 求值通道里缺的东西：缺的是哪个字段，补上它需要什么
    gaps: List[Dict[str, Any]] = field(default_factory=list)
    schema: str = SCENE_SCHEMA

    def to_dict(self) -> dict:
        return {"schema": self.schema, "model": self.model, "instances": self.instances,
                "edges": self.edges, "fields": self.fields, "timeline": self.timeline,
                "views": self.views, "mounts": self.mounts, "internals": self.internals,
                "gaps": self.gaps}

    # ---- 门禁用：每个几何量都必须有出处 ----
    def provenance_report(self) -> Dict[str, int]:
        miss = {"instances": 0, "edges": 0, "fields": 0}
        for it in self.instances:
            if not (it.get("provenance") or {}).get("source"):
                miss["instances"] += 1
        for e in self.edges:
            if not (e.get("provenance") or {}).get("source"):
                miss["edges"] += 1
        for f in self.fields:
            if not (f.get("provenance") or {}).get("source"):
                miss["fields"] += 1
        return miss

    def counts(self) -> Dict[str, int]:
        return {"instances": len(self.instances), "edges": len(self.edges),
                "fields": len(self.fields), "views": len(self.views)}


# --------------------------------------------------------------------- 声明摘要
def status_key() -> str:
    return str(space_data.roster().get("summary_status_key") or "field_status")


def model_summary(decl: Dict[str, Any]) -> Dict[str, Any]:
    """从声明里抽出"模型自己说的"摘要（前端标题栏用）。

    字段名册来自 `space_roster.json`：这里不出现声明字段名字面量，也不把缺失写成
    `0 / False / "?"` —— 缺失是 `None` 并逐条进 `field_status`（前端据此显示"未知/声明未提供"）。
    """
    out: Dict[str, Any] = {}
    status: Dict[str, Any] = {}
    for spec in space_data.summary_fields():
        key = str(spec.get("key"))
        path = str(spec.get("path") or key)
        kind = str(spec.get("kind") or "")
        value = decl_value(decl, path)
        # kind ⇒ 强转函数（查表，不是 name-dispatch 链；PY-4）。
        # kind 本身由 `space_data.summary_fields()` 数据声明，这里只决定「怎么转」。
        def _as_count(v):
            return int(v) if (is_number(v) and not isinstance(v, bool)) else None

        def _as_flag(v):
            return v if isinstance(v, bool) else None

        def _as_role_counts(v):
            return ({str(k): len(x or []) for k, x in v.items()}
                    if isinstance(v, dict) else None)

        coercer = {"count": _as_count, "flag": _as_flag,
                   "role_counts": _as_role_counts}.get(kind)
        if coercer is not None:
            value = coercer(value)
        elif "fallback_text" in spec and value is None:
            value = spec.get("fallback_text")
        out[key] = value
        if value is None:
            status[key] = gap(MISSING, path, "声明里的这个字段（模型没说 ⇒ 显示未知，不编数）")
    out[status_key()] = status
    return out


# --------------------------------------------------------------------- 校验
def validate_scene(spec: SceneSpec) -> List[str]:
    """场景自检：形状/轴/出处/角色合法性 + 契约能不能表达这个未知。返回问题列表（空 = 通过）。"""
    errs: List[str] = []
    ids = set()
    for it in spec.instances:
        i = it.get("id")
        if not i:
            errs.append("有实例没有 id")
            continue
        if i in ids:
            errs.append("实例 id 重复：%s" % i)
        ids.add(i)
        tr = it.get("transform") or {}
        for k in ("position", "scale"):
            v = tr.get(k)
            if not isinstance(v, (list, tuple)) or len(v) != 3:
                errs.append("实例 %s 的 transform.%s 不是三维向量" % (i, k))
            elif any(not is_number(x) for x in v):
                errs.append("实例 %s 的 transform.%s 里有未知分量（契约要的是数；缺的东西写在 "
                            "gaps 里，不许用 0 顶）" % (i, k))
        role_status = it.get("role_status") or {}
        if role_status.get("status") == MISSING and not role_status.get("needed"):
            errs.append("实例 %s 的角色没有名册覆盖，但没写出缺什么结构信息" % i)
    for e in spec.edges:
        for k in ("from", "to"):
            if e.get(k) not in ids:
                errs.append("连线 %s 的端点 %s 不存在" % (e.get("id"), e.get(k)))
    for f in spec.fields:
        if not (f.get("provenance") or {}).get("source"):
            errs.append("场 %s 没有出处" % f.get("id"))
    miss = spec.provenance_report()
    for k, n in miss.items():
        if n:
            errs.append("%s 有 %d 个没有出处" % (k, n))
    summary = spec.model or {}
    for key in space_data.contract_required_integers():
        if summary.get(key) is None:
            errs.append("契约 atlas.scene/1 的 model.%s 是非空整数，而声明里没有它：场景保持未知"
                        " ⇒ **不是契约有效**（缺的是声明字段，见 gaps；把它补 0 才是错的）" % key)
    depth = (spec.timeline or {}).get("depth") or {}
    if depth.get("n_layers") is None:
        errs.append("契约 timeline.depth.n_layers 同理：层数未知 ⇒ 场景不是契约有效")
    return errs


def assert_no_hardcoded_geometry(src: str) -> List[str]:
    """源码级纪律：场景构建里不许出现写死的规模常量。

    检查对象：形如「层数 = 64」「头数 = 24」这种把模型规模写进代码的常量。
    正则本身来自 `space_roster.json`（它含模型字段名，写进 Python 就成了 PY-5 的名字表）。
    """
    spec = space_data.geometry_discipline()
    pattern = spec.get("pattern")
    if not isinstance(pattern, str) or not pattern:
        raise space_data.SpaceDataError("geometry_discipline.pattern 缺失：源码纪律没法查")
    bad = []
    pat = re.compile(pattern)
    for i, line in enumerate(src.split("\n"), 1):
        if pat.search(line):
            bad.append("第 %d 行写死了规模常量：%s" % (i, line.strip()[:90]))
    return bad
