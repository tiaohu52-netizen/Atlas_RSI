"""atlas_runtime.criteria.core -- 判据求值层：判据（纯函数）× bundle ⇒ 判决（Judgment）

这一层把 `Snapshot` 里的 bundle 交给 `Criterion.fn` 求值，并把结果落成带
状态（``ok`` / ``rejected`` / ``error``）、原因与口径的 `Judgment`。
判据本身不碰模型、不碰前向——换 checkpoint 只换 snapshot，判据代码不改。

写进代码里的三条纪律（对应 contract.py 的设计目标）：
  1. **只判已有的数**：判据声明的输入 bundle 缺了 ⇒ ``rejected``，原因写缺哪个；
     不补 0、不猜、不用默认值。求值中途要到的 bundle 不存在，同样落 ``rejected``。
  2. **口径守卫机器强制**：按 ``Criterion.requires`` 逐字段检查每个输入 bundle 的
     口径——bundle 的口径值必须落在 {未知口径, 判据要求值} 之内；要求 ``n/a``
     表示只接受未知口径（不许是 train / generalization 这类真实口径）。
     「未知」的判定沿用 `Caliber.compatible_with` 的约定：``n/a`` / ``?`` / 缺失。
  3. **求值失败如实归位**：判据抛异常 ⇒ ``error``（原样带上异常信息）；
     判据返回的 ``value`` 为空 ⇒ ``rejected``（把判据自己说的话当原因）。
     两种都不许被吞成通过。

`EvalCtx` 是判据唯一能看到的视图：只读 bundle（``extra`` 里的 bundle 由调用方
显式注入，优先于 snapshot 同名 key；注入的不是 Bundle 类型就明确报错）。

`report` 是终端简报：每条判决印 命题 / 结论 / 口径 / 依赖 / 状态，最后给计数行。
"""
from __future__ import annotations
from .. import data_tables

from typing import Any, Dict, List, Mapping, Optional, Sequence


from ..contract import Bundle, Criterion, Judgment, Snapshot

# 「未知口径」的取值（与 contract.Caliber.compatible_with 对不可比口径的约定一致：
#  n/a 与 ? 都视为说不清口径；字段整个缺失同样视为说不清）
_UNKNOWN_CALIBER = data_tables.ref("protocol_tables", "core._unknown_caliber", kind="tuple")


# --------------------------------------------------------------------------- 判据上下文
class MissingBundle(KeyError):
    """snapshot 与显式注入里都没有这个 bundle key（判据求值中途撞上时用）。"""


class EvalCtx:
    """判据的只读 bundle 视图（见 contract.Criterion：fn(ctx) -> dict）。

    ``extra``：调用方显式注入的 {key: Bundle}，用于把 snapshot 之外的量喂给一次
    求值（如对照实验、临时补测的 bundle）。注入非 Bundle 值 ⇒ 明确报错，不静默降级。
    """

    def __init__(self, snapshot: Snapshot, extra: Optional[Mapping[str, Any]] = None):
        self.snapshot = snapshot
        self.extra: Dict[str, Any] = dict(extra or {})

    def has(self, key: str) -> bool:
        return key in self.extra or self.snapshot.has(key)

    def bundle(self, key: str) -> Bundle:
        if key in self.extra:
            b = self.extra[key]
            if not isinstance(b, Bundle):
                raise TypeError("extra 注入的 %r 不是 Bundle（是 %s）——判据层只认自描述 bundle，"
                                "不接受裸数值/裸 dict" % (key, type(b).__name__))
            return b
        if not self.snapshot.has(key):
            raise MissingBundle("snapshot %r 无 bundle %r" % (self.snapshot.snapshot_id, key))
        return self.snapshot.get(key)


# --------------------------------------------------------------------------- 口径守卫
def _caliber_field(caliber: Any, field: str, default: str = "n/a") -> Any:
    """按字段名读口径：先读 `Caliber` 属性，再退到 ``extra``，都没有 ⇒ default（缺失=未知）。"""
    v = getattr(caliber, field, None)
    if v in (None, ""):
        v = (getattr(caliber, "extra", None) or {}).get(field, None)
    return default if v in (None, "") else v


def _check_caliber(ctx: EvalCtx, criterion: Criterion) -> Optional[str]:
    """口径守卫：返回 None 表示通过；否则返回一条含「口径不符」的拒绝原因。

    规则（对 ``criterion.requires`` 的每个 字段→要求值）：
      每个**在场**输入 bundle 的该口径字段必须 ∈ {未知, 要求值}。
      要求值为 n/a（未知口径哨兵）时 ⇒ 只放行未知口径，真实口径一律拒。
    """
    for field, want in (criterion.requires or {}).items():
        for key in criterion.inputs:
            if not ctx.has(key):
                continue                     # 缺 bundle 由 judge 的前置检查处理
            got = _caliber_field(ctx.bundle(key).caliber, field)
            if got in _UNKNOWN_CALIBER or got == want:
                continue
            return ("口径不符：%s 的 %s=%r 不在判据要求之内"
                    "（要求 %r，只放行 要求值∪未知口径 %s）"
                    % (key, field, got, want, "/".join(_UNKNOWN_CALIBER)))
    return None


# --------------------------------------------------------------------------- 判决组装
def _base_fields(criterion: Criterion, snapshot: Snapshot) -> Dict[str, Any]:
    return dict(criterion=criterion.key, proposition=criterion.proposition,
                unit=criterion.unit, inputs=list(criterion.inputs),
                snapshot_id=snapshot.snapshot_id)


def _rejected(criterion: Criterion, snapshot: Snapshot, reason: str,
              verdict: str = "", detail: str = "") -> Judgment:
    return Judgment(status="rejected", reason=reason, verdict=verdict, detail=detail,
                    **_base_fields(criterion, snapshot))


def _error(criterion: Criterion, snapshot: Snapshot, reason: str) -> Judgment:
    return Judgment(status="error", reason=reason, **_base_fields(criterion, snapshot))


def _caliber_dict(caliber: Any) -> Dict[str, Any]:
    """Caliber / dict → 普通 dict（判决里的口径必须是可序列化的平铺结构）。"""
    if caliber is None:
        return {}
    if isinstance(caliber, dict):
        return dict(caliber)
    to_dict = getattr(caliber, "to_dict", None)
    if callable(to_dict):
        return to_dict()
    raise TypeError("判据返回的 caliber 不是 Caliber/dict：%s" % type(caliber).__name__)


def _judgment_of(criterion: Criterion, snapshot: Snapshot, out: Mapping[str, Any]) -> Judgment:
    """判据返回的 dict → Judgment（ok 与『算不出值』在这里分家）。"""
    verdict = str(out.get("verdict", "") or "")
    detail = str(out.get("detail", "") or "")
    value = out.get("value")
    if value is None:
        # 判据自己说了没有数：原因引用它的原话，不替它编一个 0
        reason = "判据算不出值：%s" % (verdict or detail or "返回 value 为空")
        return _rejected(criterion, snapshot, reason, verdict=verdict, detail=detail)
    cal = out.get("caliber")
    if cal is None:
        # 判据没指定口径 ⇒ 用它依赖的第一个在场 bundle 的口径（数是这些 bundle 算的）
        for key in criterion.inputs:
            if snapshot.has(key):
                cal = snapshot.get(key).caliber
                break
    plots = out.get("plots") or criterion.plots or []
    return Judgment(status="ok", verdict=verdict, value=value, detail=detail,
                    reason="", caliber=_caliber_dict(cal), plots=list(plots),
                    **_base_fields(criterion, snapshot))


# --------------------------------------------------------------------------- 求值入口
def judge(snapshot: Snapshot, criterion: Criterion,
          extra: Optional[Mapping[str, Any]] = None) -> Judgment:
    """单条判据求值。检查顺序：缺 bundle → 口径守卫 → 执行 fn → 归位返回值。"""
    ctx = EvalCtx(snapshot, extra)
    missing = [k for k in criterion.inputs if not ctx.has(k)]
    if missing:
        return _rejected(criterion, snapshot,
                         "缺 bundle：%s（snapshot %r 里没有这些输入，判据不予执行）"
                         % (", ".join(missing), snapshot.snapshot_id))
    bad = _check_caliber(ctx, criterion)
    if bad is not None:
        return _rejected(criterion, snapshot, bad)
    try:
        out = criterion.fn(ctx)
    except MissingBundle as e:
        return _rejected(criterion, snapshot, "缺 bundle：%s" % (e.args[0] if e.args else e))
    except Exception as e:
        return _error(criterion, snapshot, "判据抛异常：%s: %s" % (type(e).__name__, e))
    if not isinstance(out, dict):
        return _error(criterion, snapshot,
                      "判据返回的不是 dict，而是 %s（契约要求 fn(ctx) -> dict）"
                      % type(out).__name__)
    return _judgment_of(criterion, snapshot, out)


def judge_all(snapshot: Snapshot, criteria: Sequence[Criterion],
              extra: Optional[Mapping[str, Any]] = None) -> List[Judgment]:
    """按给定顺序逐条求值（顺序保持：报告/对比按判据目录次序读）。"""
    return [judge(snapshot, c, extra) for c in criteria]


# --------------------------------------------------------------------------- 序列化
def to_json(obj: Any) -> Any:
    """递归折平：Judgment→dict、numpy 标量/数组→Python 数、容器逐层折叠。

    给 API/CLI 出口用——判决的 value/plots 里可能藏着 numpy 读数，
    直接 json.dumps 会炸；这里统一折成可序列化结构，不改数值本身。
    """
    import numpy as np
    if isinstance(obj, Judgment):
        obj = obj.to_dict()
    elif hasattr(obj, "to_dict") and not isinstance(obj, (dict, list, tuple)):
        obj = obj.to_dict()
    if isinstance(obj, np.ndarray):
        return [to_json(x) for x in obj.tolist()]
    if isinstance(obj, np.generic):
        return to_json(obj.item())
    if isinstance(obj, dict):
        return {str(k): to_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_json(v) for v in obj]
    return obj


# --------------------------------------------------------------------------- 终端简报
def _as_dict(j: Any) -> Dict[str, Any]:
    return j.to_dict() if isinstance(j, Judgment) else dict(j)


def _caliber_note(caliber: Mapping[str, Any]) -> str:
    """口径一行：估计器/行集/n/聚合/scope 五件套（缺失记 ?，不编）。"""
    cal = dict(caliber or {})
    parts = []
    for label, field, unknown in (("估计器", "estimator", "?"), ("行集", "rowset", "?"),
                                  ("n", "n", 0), ("聚合", "aggregation", "?"),
                                  ("scope", "scope", "?")):
        v = cal.get(field, unknown)
        parts.append("%s=%s" % (label, unknown if v in (None, "") else v))
    extra = cal.get("extra") or {}
    if extra:
        parts.append("注记=%s" % sorted(extra))
    return " ｜ ".join(parts)


def report(js: Sequence[Any], title: str = "") -> str:
    """判决列表 → 终端简报（每条印 命题/结论/口径/依赖/状态，末尾计数）。

    ``js`` 既收 `Judgment` 也收 `to_json` 之后的 dict（CLI 拿的是 API 的 dict 出口）。
    """
    items = [_as_dict(j) for j in js]
    L: List[str] = ["=" * 88]
    if title:
        L.append(title)
        L.append("=" * 88)
    marks = {"ok": "✔", "rejected": "✘", "error": "!"}
    for i, j in enumerate(items, 1):
        status = str(j.get("status", ""))
        verdict = str(j.get("verdict", "") or "")
        if status != "ok":
            verdict = "(未出数) %s" % (j.get("reason") or j.get("detail") or "")
        value = j.get("value")
        vtxt = ""
        if status == "ok" and value is not None:
            vtxt = " ｜ value=%s" % (_short(value))
        inputs = j.get("inputs") or []
        L.append("[%d] %s %s" % (i, marks.get(status, "?"), j.get("criterion", "")))
        L.append("    命题: %s" % j.get("proposition", ""))
        L.append("    结论: %s%s" % (verdict, vtxt))
        L.append("    口径: %s" % _caliber_note(j.get("caliber")))
        L.append("    依赖: %s" % (", ".join(inputs) if inputs else "(无)"))
        L.append("    状态: %s" % status)
    counts: Dict[str, int] = {"ok": 0, "rejected": 0, "error": 0}
    for j in items:
        counts[str(j.get("status", ""))] = counts.setdefault(str(j.get("status", "")), 0) + 1
    L.append("-" * 88)
    L.append("判决 %d 条（ok %d / rejected %d / error %d）"
             % (len(items), counts["ok"], counts["rejected"], counts["error"]))
    return "\n".join(L)


def _short(value: Any) -> str:
    """简报里的一句话数值：标量给 6 位有效，dict/list 只露形状与首项，不刷屏。"""
    import numpy as np
    if isinstance(value, (int, float, np.integer, np.floating)):
        return "%.6g" % float(value)
    if isinstance(value, dict):
        head = list(value.items())[:3]
        return "{%s%s}" % (", ".join("%s=%s" % (k, _short(v)) for k, v in head),
                           " …" if len(value) > len(head) else "")
    if isinstance(value, (list, tuple, np.ndarray)):
        seq = np.asarray(value).tolist() if isinstance(value, np.ndarray) else list(value)
        return "[%s%s] (n=%d)" % (", ".join(_short(v) for v in seq[:3]),
                                  ", …" if len(seq) > 3 else "", len(seq))
    s = str(value)
    return s if len(s) <= 60 else s[:57] + "…"
