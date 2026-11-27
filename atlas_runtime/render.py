"""atlas_runtime.render -- **呈现层（L4）**：判决 → 人话报告 / 表 / 图规格

三条纪律（写进代码，不靠人记）：
  1. **口径必须印出来**（估计器 / 行集 / n / 聚合 / scope）—— 数字离开口径就没有意义
  2. **每条图规格必须绑定判决 id**（``judgment.criterion``）—— 没有绑定的图不许出现
  3. **不画图**：只出"图规格"（type / x / y / series / title / 口径注记 / 来源 bundle），
     真正的渲染由站点做（渲染层不引入 matplotlib 依赖）

标题纪律：图标题 = **结论句**（judgment.verdict），不是名词短语
（"命中率 0.5312" 而不是 "命中率"）—— 名词短语不携带结论。
"""
from __future__ import annotations
from . import data_tables

import unicodedata
from typing import Any, Dict, List, Optional, Sequence

from .contract import Judgment

#: 图规格的**内部标记**，不是契约 id：`atlas.plot` 不在 Rust 注册表里
# （`atlas schema --versions` 查不到），也没有任何读者按它分派。以前这里写着
# `atlas.plot/1` —— 那是 Python 自造的契约版本号：既没有 schema 定义它，也没有闸门校验它，
# 挂着它就像已经有一份跨工具契约（PY-7 禁的正是这种第二来源）。
#: 要跨工具交换图规格，先在 Rust 声明类型并注册 kind，再把这里换成 `artifact_id("plot", 1)`。
PLOT_SPEC = "plot"

# 口径五件套的展示顺序
CALIBER_LABELS = data_tables.ref("protocol_tables", "render.caliber_labels", kind="tuple")


# --------------------------------------------------------------------------- 宽度工具
def _w(s: str) -> int:
    """显示宽度（CJK 记 2 列）⇒ 表格能真对齐。"""
    return sum(2 if unicodedata.east_asian_width(c) in ("W", "F") else 1 for c in str(s))


def _pad(s: str, width: int, align: str = "left") -> str:
    d = width - _w(s)
    if d <= 0:
        return str(s)
    return str(s) + " " * d if align == "left" else " " * d + str(s)


def _clip(s: str, width: int) -> str:
    """按显示宽度截断（超出加 "…"）。"""
    s = str(s)
    if _w(s) <= width:
        return s
    out = ""
    for c in s:
        if _w(out + c) > width - 1:
            break
        out += c
    return out + "…"


# --------------------------------------------------------------------------- 口径
def caliber_of(j: Judgment) -> Dict[str, Any]:
    """判决的口径（缺失时给出占位，绝不编）。"""
    cal = dict(j.caliber or {})
    out = {}
    for f in CALIBER_FIELDS:
        v = cal.get(f, None)
        if f == "n":
            out[f] = 0 if v is None else v
        else:
            out[f] = "?" if v in (None, "") else str(v)
    out["extra"] = cal.get("extra") or {}
    return out


def caliber_note(j: Judgment) -> str:
    """口径注记（一行，站点直接用）。"""
    c = caliber_of(j)
    return " ｜ ".join("%s=%s" % (lab, c[f]) for lab, f in zip(CALIBER_LABELS, CALIBER_FIELDS))


def _status_mark(status: str) -> str:
    return {"ok": "✔", "rejected": "✘", "error": "!"}.get(status, "?")


# --------------------------------------------------------------------------- 报告
def render_judgments(js: Sequence[Judgment], title: str = "") -> str:
    """人话报告：命题句 → 结论 → **口径** → 依赖的 bundle → 状态。"""
    L = ["=" * 108]
    if title:
        L.append(title)
        L.append("=" * 108)
    scopes: List[str] = []
    for i, j in enumerate(js, 1):
        cal = caliber_of(j)
        if cal["scope"] not in ("?", "n/a") and cal["scope"] not in scopes:
            scopes.append(cal["scope"])
        verdict = j.verdict or "(未出数)"
        if j.status != "ok":
            verdict = "(未出数) %s" % (j.reason or j.detail or "")
        L.append("[%d] %s %s" % (i, _status_mark(j.status), j.criterion))
        L.append("    命题: %s" % j.proposition)
        L.append("    结论: %s" % verdict)
        L.append("    口径: %s" % caliber_note(j))
        L.append("    依赖: %s" % (", ".join(j.inputs) if j.inputs else "(无)"))
        L.append("    状态: %s" % j.status)
        if j.detail and j.status == "ok":
            L.append("    说明: %s" % j.detail.replace("\n", " "))
    L.append("-" * 108)
    ok = sum(1 for j in js if j.status == "ok")
    rej = sum(1 for j in js if j.status == "rejected")
    err = sum(1 for j in js if j.status == "error")
    L.append("判决 %d 条（ok %d / rejected %d / error %d）｜ scope 口径：%s"
             % (len(js), ok, rej, err, (", ".join(scopes) if scopes else "（无）")))
    return "\n".join(L)


def render_table(js: Sequence[Judgment]) -> str:
    """对齐的表格视图（宽度按 CJK 计算）。

    ★ 口径五件套（估计器/行集/n/聚合/scope）**一件不少**地印出来。
    """
    head = ["状态", "判据", "命题", "结论", "scope", "n", "估计器", "行集", "聚合"]
    rows: List[List[str]] = []
    for j in js:
        cal = caliber_of(j)
        rows.append([
            "%s %s" % (_status_mark(j.status), j.status),
            j.criterion,
            _clip(j.proposition, 26),
            _clip(j.verdict or ("(未出数) " + (j.reason or "")), 34),
            cal["scope"],
            str(cal["n"]),
            _clip(cal["estimator"], 22),
            _clip(cal["rowset"], 18),
            _clip(cal["aggregation"], 20),
        ])
    widths = [max(_w(head[i]), max((_w(r[i]) for r in rows), default=0)) for i in range(len(head))]
    out = ["  ".join(_pad(head[i], widths[i]) for i in range(len(head)))]
    out.append("  ".join("-" * widths[i] for i in range(len(head))))
    for r in rows:
        out.append("  ".join(_pad(r[i], widths[i]) for i in range(len(head))))
    out.append("")
    out.append("判决 %d 条（ok %d / rejected %d / error %d）"
               % (len(js), sum(1 for j in js if j.status == "ok"),
                  sum(1 for j in js if j.status == "rejected"),
                  sum(1 for j in js if j.status == "error")))
    return "\n".join(out)


# --------------------------------------------------------------------------- 图规格
def _extract_series(value: Any, base: Dict[str, Any], cname: str) -> Optional[dict]:
    """从判决值抽 (type, x, y, series)；抽不出 ⇒ None（不出图）。"""
    typ = str(base.get("type") or "bar")
    x_hint = base.get("x") or {}
    y_hint = base.get("y") or {}
    x_name = str(x_hint.get("name") or "x")
    y_name = str(y_hint.get("name") or "值")
    y_unit = y_hint.get("unit")
    labels = [str(v) for v in (x_hint.get("labels") or [])]

    def _mk(xs, series):
        return {"type": typ, "x": {"name": x_name, "labels": list(xs)},
                "y": {"name": y_name, "unit": y_unit}, "series": series}

    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        xs = labels if len(labels) == 1 else [cname]
        return _mk(xs, [{"name": cname, "data": [float(value)]}])
    if isinstance(value, (list, tuple)):
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value):
            return None
        data = [float(v) for v in value]
        xs = labels if len(labels) == len(data) else [str(i) for i in range(len(data))]
        return _mk(xs, [{"name": cname, "data": data}])
    if isinstance(value, dict):
        items = dict(value)
        for lk in ("labels", "x_labels", "categories"):
            if lk in items and isinstance(items[lk], (list, tuple)):
                labels = [str(v) for v in items[lk]]
                items.pop(lk)
                break
        if not items:
            return None
        if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in items.values()):
            data = [float(v) for v in items.values()]
            xs = labels if len(labels) == len(data) else [str(k) for k in items]
            return _mk(xs, [{"name": y_name if y_name != "值" else cname, "data": data}])
        if all(isinstance(v, (list, tuple)) for v in items.values()):
            lens = {len(v) for v in items.values()}
            if len(lens) != 1:
                return None
            n = lens.pop()
            xs = labels if len(labels) == n else [str(i) for i in range(n)]
            series = [{"name": str(k), "data": [float(x) for x in v]} for k, v in items.items()]
            return _mk(xs, series)
    return None


def render_plot_spec(judgment: Judgment) -> Optional[dict]:
    """判决 → 图规格（**只出规格，不画图**）。

    ★ **必须绑定判决 id**：没有 ``judgment.criterion`` 的图不许出现 ⇒ 直接报错。
    ★ 标题 = **结论句**（judgment.verdict），不是名词短语。
    """
    cid = str(getattr(judgment, "criterion", "") or "")
    if not cid:
        raise ValueError("图规格必须绑定判决 id（judgment.criterion）—— 没有绑定的图不许出现")
    if judgment.status != "ok":
        return None
    base: Dict[str, Any] = {}
    if judgment.plots:
        base = dict(judgment.plots[0] or {})
    ext = _extract_series(judgment.value, base, cid)
    if ext is None:
        return None
    cal = caliber_of(judgment)
    return {
        "spec": PLOT_SPEC,
        "judgment": cid,                       # ★ 绑定（图与判决一一对应）
        "criterion": cid,
        "status": judgment.status,
        "type": ext["type"],
        "title": judgment.verdict or judgment.proposition,   # ★ 结论句
        "proposition": judgment.proposition,
        "x": ext["x"],
        "y": ext["y"],
        "series": ext["series"],
        "unit": judgment.unit,
        "caliber": cal,
        "caliber_note": caliber_note(judgment),
        "sources": list(judgment.inputs),
        "snapshot_id": judgment.snapshot_id,
    }


def render_plot_specs(js: Sequence[Judgment]) -> List[dict]:
    """一批判决 → 图规格列表（**过滤掉没有绑定的图**）。"""
    out: List[dict] = []
    for j in js:
        try:
            spec = render_plot_spec(j)
        except ValueError:
            continue
        if spec and spec.get("judgment"):
            out.append(spec)
    return out
