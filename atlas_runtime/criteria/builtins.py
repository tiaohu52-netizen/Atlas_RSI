"""atlas_runtime.criteria.builtins -- 内置判据（**纯函数**，只看 bundle）

每条判据 = 一个可判命题 + 依赖的 bundle + 一个纯函数。
**换 checkpoint 时，这些函数一行不改**（只换 snapshot）⇒ "任何 checkpoint 都有完整运行逻辑"。

判据分三种形态：
  读数型：某个量是多少（readout.hit / readout.nll）
  比较型：两个 bundle 的差（abl.bloat 虚胖度 / abl.state_loss 状态分布损失）
  预算型：一个分配结构长什么样（attn.budget 注意力预算）
"""
from __future__ import annotations
from atlas_runtime.py_discipline import recognition


from .. import data_tables, ir_eval, ir_fold
from ..contract import Criterion
from .core import EvalCtx

REGISTRY = {}


def _percent_points_factor() -> float:
    """百分点缩放因子来自**声明数据**，不是 Python 里的 `100.0`（PY-6）。"""
    return float(data_tables.entries("caliber", "percentage_points_factor"))


def _bundle_values(ctx: EvalCtx, key: str) -> list:
    """L1 读数按原样展平成数组（只搬运，不做算术）。"""
    import numpy as np
    return np.asarray(ctx.bundle(key).value, dtype=np.float64).reshape(-1).tolist()


def _mean(values: list) -> float:
    """一组 L1 读数的均值是 L2 ⇒ 交 `atlas.estimator_mean` 由 Rust 求值。"""
    return float(ir_eval.evaluate("estimator_mean", [("x", values, "scalar")],
                                  out_unit="scalar"))


def register(c: Criterion) -> Criterion:
    REGISTRY[c.key] = c
    return c


def _ensure_corpus_criteria() -> None:
    """把**语料侧**的判据也注册进来（否则语料消费层进不了同一批判据机制）。

    延迟导入：corpus.py 依赖 criteria.core，延迟可避免循环导入。
    """
    if any(k.startswith("corpus.") for k in REGISTRY):
        return
    try:
        from ..corpus import CORPUS_CRITERIA
    except Exception:
        return
    for c in CORPUS_CRITERIA:
        register(c)


def all_criteria() -> list:
    _ensure_corpus_criteria()
    return [REGISTRY[k] for k in sorted(REGISTRY)]


# ------------------------------------------------------------------ 读数型
def _c_readout_hit(ctx: EvalCtx) -> dict:
    v = _mean(_bundle_values(ctx, "readout.hit"))
    return {"verdict": "命中率 %.4f" % v, "value": v, "detail": "teacher-forced 逐位置 top-1 命中真人 token"}


register(Criterion(
    key="readout.hit",
    proposition="模型在真人正文上的逐 token 命中率",
    fn=_c_readout_hit, inputs=["readout.hit"], unit="probability",
    requires={"scope": "n/a"},
    note="读数型：只报数，不下判决",
    plain="这个模型在真人正文上，自己能续对 {value:.2%} 的下一个字。"))


def _c_readout_nll(ctx: EvalCtx) -> dict:
    v = _mean(_bundle_values(ctx, "readout.nll"))
    return {"verdict": "NLL %.4f nats" % v, "value": v, "detail": "逐位置负对数似然（越低越好）"}


register(Criterion(
    key="readout.nll",
    proposition="模型给真人 token 的负对数似然",
    fn=_c_readout_nll, inputs=["readout.nll"], unit="nll",
    note="读数型",
    plain="这个模型给真人写的下一个字，平均每字差 {value:.2f} 个自然对数（越小越准）。"))


# ------------------------------------------------------------------ 预算型
def _seg(ctx: EvalCtx, cond: str):
    """取某条件下的 12 段注意力份额（缺失 ⇒ 返回 None）。"""
    import numpy as np
    for k in ("abl.attn_seg@%s" % cond, "attn.seg_share@%s" % cond, "attn.seg_share"):
        if ctx.has(k):
            return np.asarray(ctx.bundle(k).value, dtype=np.float64)
    return None


def _c_attn_budget(ctx: EvalCtx) -> dict:
    seg = _seg(ctx, "A_orig")
    if seg is None:
        return {"verdict": "无注意力段数据", "value": None, "detail": "需要 attn.seg_share bundle"}
    names = ctx.bundle("abl.attn_seg@A_orig").axes.get("segment").labels if ctx.has("abl.attn_seg@A_orig") else []
    out = {}
    for i, nm in enumerate(names or []):
        if nm in ("system", "body", "user_head", "本章大纲"):
            out[nm] = float(seg[i])
    if "本章大纲" in out:
        out["outline"] = out["本章大纲"]
    return {"verdict": "注意力预算：" + " ｜ ".join("%s %.2f%%" % (k, v * 100) for k, v in out.items() if k in ("system", "body", "user_head", "本章大纲")),
            "value": out, "detail": "各段注意力份额（12 段 bin 等权口径）"}


register(Criterion(
    key=recognition("attn.budget"),
    proposition="注意力预算分配：各段拿到多少注意力",
    fn=_c_attn_budget, inputs=["abl.attn_seg@A_orig"], unit="share",
    note="预算型：注意力是模型状态的一部分，可被训练改写",
    plain="这个模型把注意力分给了：提示词段 {system:.1%}、用户段 {user_head:.1%}、本章大纲 {outline:.1%}、正文 {body:.1%}。"))


# ------------------------------------------------------------------ 比较型：虚胖度
def _c_attn_bloat(ctx: EvalCtx) -> dict:
    """整条算术链是一份 IR 文档，由 Rust 公式一次求值（PY-1 / PY-6）。

    ``scaled_ratio`` 的公式注释本就写明「scale 声明进来，所以 Python 里没有 *100.0」；
    这里把它兑现。coverage <= 0 时分母这个事实缺失 ⇒ 不建 per_pp 节点、读数记 None
    并点名原因，不用 NaN / 0 冒充结果（禁止项 5）。
    """
    seg = _seg(ctx, "A_orig")
    if seg is None or not ctx.has("abl.hit@A_orig") or not ctx.has("abl.hit@C_empty"):
        return {"verdict": "缺消融条件数据", "value": None,
                "detail": "需要 attn.seg_share@A_orig + abl.hit@A_orig + abl.hit@C_empty"}
    names = []
    if ctx.has("abl.attn_seg@A_orig"):
        ax = ctx.bundle("abl.attn_seg@A_orig").axes.get("segment")
        names = list(ax.labels) if ax else []
    if "system" not in names:
        return {"verdict": "段轴里没有 system", "value": None, "detail": "段名: %s" % names}
    i_sys = names.index("system")
    i_body = names.index("body") if "body" in names else None
    cov = float(seg[i_sys])
    factor = _percent_points_factor()

    inputs = [
        ("hit_a", "scalar", _bundle_values(ctx, "abl.hit@A_orig"), "measurement"),
        ("hit_c", "scalar", _bundle_values(ctx, "abl.hit@C_empty"), "measurement"),
        ("cov", "scalar", cov, "measurement"),
        ("factor", "scalar", factor, "caliber"),
    ]
    nodes = [
        ir_fold.node("mean_a", "estimator_mean", [("x", "hit_a")], "scalar"),
        ir_fold.node("mean_c", "estimator_mean", [("x", "hit_c")], "scalar"),
        ir_fold.node("d_hit", "sub",
                     [("x", "node:mean_a"), ("y", "node:mean_c")], "scalar"),
        ir_fold.node("d_hit_pp", "scaled_value",
                     [("x", "node:d_hit"), ("factor", "factor")], "scalar"),
        ir_fold.node("d_hit_pp_abs", "scaled_abs",
                     [("x", "node:d_hit"), ("factor", "factor")], "scalar"),
        ir_fold.node("cov_pp", "scaled_value",
                     [("x", "cov"), ("factor", "factor")], "scalar"),
    ]
    outputs = [("o." + n["id"], n["id"], n["id"]) for n in nodes]
    if cov > 0:
        nodes.append(ir_fold.node(
            "per_pp", "scaled_ratio",
            [("x", "node:d_hit"), ("y", "cov"), ("scale", "factor")], "scalar"))
        outputs.append(("o.per_pp", "per_pp", "per_pp"))
    doc = ir_fold.document(
        "ir.criteria.attn_bloat", inputs, nodes, outputs,
        meta={"why": "虚胖判据的均值/差/比值/百分点换算都是 L2：算术只有一份，在 model_math.atlas",
              "formula_home": "crates/atlas-formula/formulas/model_math.atlas",
              "caliber": "atlas_runtime/data/caliber.json#percentage_points_factor",
              "claim_boundary": "coverage<=0 ⇒ hit_per_pp 不可识别，不产读数"})
    folded = ir_fold.run_document(doc)

    d_hit = float(folded["o.d_hit"]["value"])
    per_pp = (float(folded["o.per_pp"]["value"]) if "o.per_pp" in folded else None)
    val = {"coverage": cov, "d_hit": d_hit, "hit_per_pp": per_pp,
           "d_hit_pp": float(folded["o.d_hit_pp"]["value"]),
           "d_hit_pp_abs": float(folded["o.d_hit_pp_abs"]["value"]),
           "body_share": float(seg[i_body]) if i_body is not None else None}
    ratio_text = ("每 1%% 注意力换 %.4f pp hit" % per_pp) if per_pp is not None else \
        "每 1%% 注意力换多少 pp hit：不可识别（coverage=%.4f，分母这个事实缺失）" % cov
    return {"verdict": "system 覆盖率 %.2f%% ｜ 置空后 hit Δ=%+.5f（%s）"
                       % (float(folded["o.cov_pp"]["value"]), d_hit, ratio_text),
            "value": val,
            "detail": "虚胖度 = 覆盖率 ÷ 有效贡献；有效贡献趋 0 ⇒ 虚胖",
            "derivation": {"computation": doc["id"],
                           "formulas": [n["op"] for n in nodes],
                           "per_pp": folded.get("o.per_pp", {}).get("derivation"),
                           "missing": [] if per_pp is not None else [
                               {"quantity": "hit_per_pp",
                                "reason": "coverage<=0：分母缺失，不产读数"}]}}


register(Criterion(
    key=recognition("attn.bloat"),
    proposition="system 段是否虚胖：占多少注意力 vs 换到多少收益",
    fn=_c_attn_bloat, inputs=["abl.attn_seg@A_orig", "abl.hit@A_orig", "abl.hit@C_empty"],
    unit="share", compare=True,
    note="比较型：条件 C_empty 把 system 置空，其余不动",
    plain="提示词段白占了 {coverage:.1%} 的注意力，可把它整个删掉，命中率只掉 {d_hit_pp_abs:.3f} 个百分点 ⇒ 这份注意力几乎是空的。"))


# ------------------------------------------------------------------ 比较型：状态分布损失
def _c_state_loss(ctx: EvalCtx) -> dict:
    kh, ko = "abl.hit@ctx_human", "abl.hit@ctx_own"
    if not (ctx.has(kh) and ctx.has(ko)):
        return {"verdict": "缺自轨迹条件", "value": None, "detail": "需要 %s / %s" % (kh, ko)}
    hh = _mean(_bundle_values(ctx, kh))
    ho = _mean(_bundle_values(ctx, ko))
    d = float(ir_eval.evaluate("sub", [("x", hh, "scalar"), ("y", ho, "scalar")],
                               out_unit="scalar"))
    return {"verdict": "状态分布损失 = %.5f（真人轨迹 %.4f − 自己轨迹 %.4f）" % (d, hh, ho),
            "value": d, "detail": "目标序列都是真人正文，唯一差别是上文是谁写的"}


register(Criterion(
    key="abl.state_loss",
    proposition="状态分布损失：把上文换成模型自己写的，决策掉多少",
    fn=_c_state_loss, inputs=["abl.hit@ctx_human", "abl.hit@ctx_own"],
    unit="probability", compare=True,
    note="比较型：理想模型的可测定义（自轨迹决策能力 ≈ 真人轨迹决策能力 ⇒ 损失→0）"))


# ------------------------------------------------------------------ 注册入口
def load_builtins() -> dict:
    _ensure_corpus_criteria()
    return dict(REGISTRY)
