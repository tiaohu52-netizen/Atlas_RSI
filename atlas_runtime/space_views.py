"""atlas_runtime.space_views -- 动效脚本与视图（**人话由数据模板渲染，数字由 IR 求**）。

视图是"这一眼看到什么"：机位用方向表示（距离由引擎按当前模型的实际尺寸算 ⇒ 换模型
不用改机位），文案全部来自 `space_roster.json` 的 `views` 段。

PY-6 在文案上的落点：声明没说的事情**写成"未知/声明未提供"**，不写成 0 层、0 参数、
"这个模型没有专家分叉"。`is_moe` 尤其明显——`False` 是模型说了没有，`None` 是模型没说，
以前两者被折叠成同一句话。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import space_data
from .space_declaration import known_int, known_map, known_number
from .space_geometry import Placer
from .space_ir import SpaceIr
from . import space_data
from .space_schema import model_summary

# role_cn 是「角色 ⇒ 呈现名」的名册数据，归 space_data 装载器所有；
# 以前误从 space_schema 导入，导致整族模块一 import 就断（零测试覆盖时没被发现）。
role_cn = space_data.role_cn
from .space_values import MISSING, gap, is_number, text_or

DIGITS = 4


# --------------------------------------------------------------------- 数字文案
def number_text(value: Any) -> str:
    """人话里的数字：NaN / None ⇒ 破折号或"未知"（没有这个量就明说没有）。"""
    spec = space_data.human_numbers()
    if value is None:
        return str(spec.get("nan_dash") or "—")
    try:
        v = float(value)
    except (TypeError, ValueError):
        return str(spec.get("nan_dash") or "—")
    if v != v:
        return str(spec.get("nan_dash") or "—")
    return str(spec.get("scalar_format") or "%.3f") % v


def human_params(n: Optional[int], ir: Optional[SpaceIr] = None) -> Tuple[str, List[Dict[str, Any]]]:
    """参数量 ⇒ 「多少亿 / 多少万」。除法由 `atlas.ratio` 求；单位与量级来自数据。"""
    if n is None:
        return str((space_data.human_numbers().get("unknown_text") or "未知")), []
    units = list((space_data.human_numbers().get("param_units") or []))
    gaps: List[Dict[str, Any]] = []
    if not units:
        return number_text(float(n)), [gap(MISSING, "human_numbers.param_units",
                                            "量级单位数据（亿/万的除数与格式）")]
    chosen = None
    for unit in units:
        scale = unit.get("scale")
        if is_number(scale) and float(n) >= float(scale):
            chosen = unit
            break
    if chosen is None:
        return str(int(n)), []
    channel = ir if ir is not None else SpaceIr("ir.space.text")
    derived = Placer(channel).ratio(float(n), float(chosen.get("scale")), "count",
                                    "human_params.%s" % chosen.get("label"),
                                    estimator="ir.space.human_scale")
    channel.resolve()
    if derived.value is None:
        gaps.append(derived.gap or gap(MISSING, "human_params", "IR 求值通道"))
        return number_text(None), gaps
    fmt = str(chosen.get("format") or "%.2f")
    return "%s %s" % (fmt % derived.value, chosen.get("label")), gaps


# --------------------------------------------------------------------- 动效脚本
def build_timeline(decl: Dict[str, Any], fields: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """动效脚本：一次前向 = 一道波沿深度推进；每层的亮度取自实测场。"""
    n_layers = known_int(decl, "n_layers")
    if n_layers is None:
        layers = known_map(decl, "structure.layers")
        n_layers = len(layers) if layers is not None else None
    spec = space_data.layout().get("timeline") or {}
    layers_key = str(spec.get("layers_key") or "")

    def _first(kind: str) -> Optional[Dict[str, Any]]:
        for f in fields:
            if f.get("kind") == kind:
                return f
        return None

    wave = _first("per_layer_vector") or _first("per_layer_matrix")
    attn = _first("attn_flow")
    param = _first("per_module")
    note_key = "attention_note"
    attn_note = str(spec.get(note_key) or "") if spec.get(note_key) else None
    return {
        "model": str(spec.get("model") or "forward_pass"),
        "duration_s": float(spec.get("duration_s")) if is_number(spec.get("duration_s")) else None,
        "depth": {"axis": "z", layers_key: n_layers,
                  "driver": wave.get("id") if wave else None,
                  "status": "declared" if n_layers is not None else MISSING,
                  "note": None if n_layers is not None else
                          "层数未声明 ⇒ 波沿深度推进的格点数不知道（不补一个默认层数）"},
        "attention": {"enabled": attn is not None, "driver": attn.get("id") if attn else None,
                      "note": attn_note or (
                          "注意力流：逐 query→key 光带（实测）" if attn else
                          "注意力流需要 attn_flow 场（探针产出逐 query→top-k key 边）")},
        "params": {"enabled": param is not None, "driver": param.get("id") if param else None},
    }


# --------------------------------------------------------------------- 视图
def build_views(decl: Dict[str, Any], instances: Sequence[Dict[str, Any]],
                fields: Sequence[Dict[str, Any]], ir: Optional[SpaceIr] = None,
                gaps: Optional[List[Dict[str, Any]]] = None
                ) -> List[Dict[str, Any]]:
    """视图 = 几个预设机位，每个都说明"这一眼看到什么"（人话）。"""
    ms = model_summary(decl)
    roster = space_data.views()
    cap = known_map(decl, "capabilities") or {}
    kinds = known_map(decl, "capabilities.layer_kinds") or {}
    kind_txt = "；".join(
        "%d 层是 %s" % (v, " + ".join(role_cn(r) for r in str(k).split("+")))
        for k, v in sorted(kinds.items(), key=lambda kv: -kv[1])) or str(
        roster.get("overview", {}).get("unknown_kind") or "结构未知")
    fork_ids = [i["id"] for i in instances if role_flag_of(i.get("role")) is True]
    text_gaps: List[Dict[str, Any]] = list(gaps or [])
    human, extra_gaps = human_params(ms.get("n_params"), ir)
    text_gaps.extend(extra_gaps)
    unknown = str(space_data.human_numbers().get("unknown_text") or "未知")
    overview = roster.get("overview") or {}
    depth = roster.get("depth") or {}
    layers_view = roster.get("layers_view") or {}
    fork = roster.get("fork") or {}
    layout = space_data.layout()
    layers_key = str((layout.get("model_fields") or {})["layers"])
    caps = layout.get("bind_caps") or {}
    cap_overview = int(caps["overview"]) if is_number(caps.get("overview")) else None
    cap_fork = int(caps["fork"]) if is_number(caps.get("fork")) else None
    ids = [i["id"] for i in instances]
    views = [
        {"id": str(overview.get("id")), "title": str(overview.get("title")),
         "what_it_says": str(overview.get("plain")) % (
             text_or(ms.get("name"), unknown),
             text_or(ms.get(layers_key), unknown), human,
             text_or(known_number(decl, "capabilities.width"), unknown),
             text_or(known_number(decl, "capabilities.heads"), unknown), kind_txt),
         "camera": {"dir": list(overview.get("camera") or [])},
         "binds": ids[:cap_overview] if cap_overview else ids},
        {"id": str(depth.get("id")), "title": str(depth.get("title")),
         "what_it_says": str(depth.get("plain")),
         "camera": {"dir": list(depth.get("camera") or [])},
         "binds": ids[:cap_overview] if cap_overview else ids},
        {"id": str(layers_view.get("id")), "title": str(layers_view.get("title")),
         "what_it_says": str(layers_view.get("plain")),
         "camera": {"dir": list(layers_view.get("camera") or [])},
         "binds": ids[:cap_overview] if cap_overview else ids},
        {"id": str(fork.get("id")), "title": str(fork.get("title")),
         "what_it_says": _fork_text(ms.get("is_moe"), fork),
         "camera": {"dir": list(fork.get("camera") or [])},
         "binds": (fork_ids[:cap_fork] if cap_fork else fork_ids) or
                  (ids[:cap_overview] if cap_overview else ids)},
    ]
    return views


def _fork_text(is_moe: Any, fork: Dict[str, Any]) -> str:
    """`False` = 模型说了没有分叉；`None` = 模型没说。两者不能折成同一句话。"""
    if is_moe is True:
        return str(fork.get("declared_yes"))
    if is_moe is False:
        return str(fork.get("declared_no"))
    return str(fork.get("undeclared"))


def role_flag_of(role: Any) -> Any:
    from .space_schema import role_flag

    return role_flag(role, "fork") if isinstance(role, str) else None
