#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tests/test_inner.py -- 内部几何（逐层表示 / 逐头）与 4bit 量化底座的自检

覆盖：
  T1 逐层表示几何：出数、轴长、取值范围、余弦口径
  T2 逐头几何：出数、轴长、熵/回看距离/输出份额的取值与和为 1
  T3 逐头熵 ≡ attention 探针的 attn.entropy（同帧 ⇒ 同一口径，可对读）
  T4 4bit NF4 量化：相对误差量级、码本落点、双重量化不炸
  T5 量化底座：模型读数确实变了，且变幅有限
  T6 源码纪律：内部探针无模型专属记号
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
RUNTIME = os.path.dirname(HERE)
PKG_PARENT = os.path.dirname(RUNTIME)
for _p in (RUNTIME, PKG_PARENT, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from atlas_runtime.contract import Snapshot          # noqa: E402
from atlas_runtime.probes.attention import AttentionProbe  # noqa: E402
from atlas_runtime.probes.base import ProbeContext, ProbeRegistry  # noqa: E402
from atlas_runtime.probes.inner import HeadGeomProbe, InnerGeomProbe  # noqa: E402
from atlas_runtime import quant as AQ                 # noqa: E402
from atlas_runtime.declaration import declare         # noqa: E402

from atlas_runtime.synth import ToyConfig              # noqa: E402

from test_probes import RopeToyLM, make_batch   # noqa: E402

FAILED = []


def chk(name, cond, detail=""):
    if cond:
        print("  PASS  %s" % name)
    else:
        print("  FAIL  %s  %s" % (name, detail))
        FAILED.append(name)


def run(model, batch, which=("inner", "head")):
    man = declare(model, name=type(model).__name__)
    reg = ProbeRegistry()
    if "inner" in which:
        reg.register(InnerGeomProbe())
    if "head" in which:
        reg.register(HeadGeomProbe())
    if "attn" in which:
        reg.register(AttentionProbe())
    ctx = ProbeContext(model, man, batch, device="cpu", snapshot_id="t",
                       script="tests", model_hash=man.get("weight_hash", ""))
    bundles = reg.run(ctx)
    snap = Snapshot(os.path.join(HERE, "_tmp_inner"), "t", {"model": type(model).__name__})
    for b in bundles:
        snap.put(b)
    return snap, man


def main() -> int:
    torch.manual_seed(7)
    cfg = ToyConfig(num_experts=0)
    model = RopeToyLM(cfg).eval()
    batch = make_batch(vocab=64, T=144, n_seg=12, per=12, seed=0)
    batch.extra["attn_frame"] = "evaluated"

    print()
    print("=" * 90)
    print("T1 逐层表示几何")
    print("=" * 90)
    snap, man = run(model, batch, which=("inner",))
    for key in ("inner.eff_rank", "inner.anisotropy", "inner.top2_share",
                "inner.mean_norm", "inner.carry", "inner.drift"):
        chk("%s 出数" % key, snap.has(key))
    if snap.has("inner.carry"):
        cv = np.asarray(snap.get("inner.carry").value)
        dv = np.asarray(snap.get("inner.drift").value)
        chk("carry 是合法余弦（∈[-1,1]）", bool(cv.size) and np.all(np.abs(cv) <= 1 + 1e-6),
            str(cv[:5]))
        ok = ~np.isnan(dv)
        chk("drift 是合法余弦（∈[-1,1]，末层无下一层⇒留空）",
            bool(dv.size) and ok.sum() == dv.size - 1 and np.all(np.abs(dv[ok]) <= 1 + 1e-6),
            str(dv))
        chk("carry/drift 轴长 = 层数", len(cv) == len(snap.get("inner.eff_rank").axes["layer"].labels),
            "%d vs %d" % (len(cv), len(snap.get("inner.eff_rank").axes["layer"].labels)))
    if snap.has("inner.eff_rank"):
        ev = np.asarray(snap.get("inner.eff_rank").value)
        chk("有效秩在 (0, 宽度] 内", bool(ev.size) and np.all(ev > 0) and
            np.all(ev <= cfg.hidden_size + 1e-6), str(ev))
    if snap.has("inner.anisotropy"):
        an = np.asarray(snap.get("inner.anisotropy").value)
        chk("公共方向强度 ∈ [0,1]", bool(an.size) and np.all(an >= 0) and np.all(an <= 1 + 1e-6),
            str(an))
    if snap.has("inner.top2_share"):
        t2 = np.asarray(snap.get("inner.top2_share").value)
        chk("前 2 方向能量占比 ∈ [0,1]", bool(t2.size) and np.all(t2 >= 0) and np.all(t2 <= 1 + 1e-6),
            str(t2))

    print()
    print("=" * 90)
    print("T2 逐头几何")
    print("=" * 90)
    snap2, _ = run(model, batch, which=("head",))
    for key in ("head.entropy", "head.reach", "head.local_mass",
                "head.output_share", "head.profile", "head.effective"):
        chk("%s 出数" % key, snap2.has(key))
    if snap2.has("head.entropy"):
        E = np.asarray(snap2.get("head.entropy").value)
        chk("逐头熵 ≥ 0", bool(E.size) and np.all(E >= -1e-9), str(E))
        chk("逐头熵 ≤ log(T)", bool(E.size) and np.all(E <= np.log(144) + 1e-6), str(E))
        chk("熵矩阵形状 = (层, 头)", E.ndim == 2, str(E.shape))
    if snap2.has("head.reach"):
        R = np.asarray(snap2.get("head.reach").value)
        chk("回看距离 ≥ 0", bool(R.size) and np.all(R >= -1e-9), str(R))
        chk("回看距离 ≤ 序列长度", bool(R.size) and np.all(R <= 144 + 1e-6), str(R))
    if snap2.has("head.local_mass"):
        L = np.asarray(snap2.get("head.local_mass").value)
        chk("近处质量 ∈ [0,1]", bool(L.size) and np.all(L >= -1e-9) and np.all(L <= 1 + 1e-6), str(L))
    if snap2.has("head.output_share"):
        S = np.asarray(snap2.get("head.output_share").value)
        sums = np.nansum(S, axis=1)
        chk("每层各头输出份额之和 = 1", bool(sums.size) and np.allclose(sums, 1.0, atol=1e-4),
            str(sums))
    if snap2.has("head.profile"):
        P = np.asarray(snap2.get("head.profile").value)
        chk("剖面每层和 = 1", bool(P.size) and np.allclose(np.nansum(P, axis=2), 1.0, atol=1e-4),
            str(np.nansum(P, axis=2)))
    if snap2.has("head.effective"):
        eff = np.asarray(snap2.get("head.effective").value)
        nh = np.asarray(snap2.get("head.entropy").value).shape[1]
        chk("有效头数 ∈ [1, 头数]", bool(eff.size) and np.all(eff >= 1 - 1e-6) and
            np.all(eff <= nh + 1e-6), "%s (n_heads=%d)" % (eff, nh))

    print()
    print("=" * 90)
    print("T3 逐头熵 ≡ attn.entropy（同帧同口径 ⇒ 可对读）")
    print("=" * 90)
    snap3, _ = run(model, batch, which=("head", "attn"))
    if snap3.has("head.entropy") and snap3.has("attn.entropy"):
        E = np.asarray(snap3.get("head.entropy").value)
        a = float(np.asarray(snap3.get("attn.entropy").value).reshape(-1)[0])
        mine = float(np.nanmean(E))
        chk("逐头熵的均值 ≡ attention 探针的熵（差 < 1e-4）", abs(mine - a) < 1e-4,
            "head=%.6f attn=%.6f" % (mine, a))

    print()
    print("=" * 90)
    print("T4 4bit NF4 量化")
    print("=" * 90)
    torch.manual_seed(1)
    w = torch.randn(64, 256, dtype=torch.float32)
    codes, scales, deq = AQ.quantize_nf4(w, block=64, double_quant=True)
    rel = float(torch.linalg.vector_norm(w - deq) / torch.linalg.vector_norm(w))
    chk("随机权重的相对误差在 NF4 的量级（< 0.15）", rel < 0.15, "rel=%.4f" % rel)
    chk("码本只用 16 个点", int(codes.max().item()) < 16, str(int(codes.max().item())))
    # 落在码本上的值必须精确还原
    cb = AQ.codebook()
    probe = cb[3].expand(1, 64).contiguous() * 0.5
    _c, _s, d2 = AQ.quantize_nf4(probe, block=64, double_quant=False)
    chk("码本点被精确还原", float((probe - d2).abs().max()) < 1e-6,
            "err=%.3g" % float((probe - d2).abs().max()))
    # 双重量化不炸
    _c2, _s2, d3 = AQ.quantize_nf4(w, block=64, double_quant=True)
    rel3 = float(torch.linalg.vector_norm(w - d3) / torch.linalg.vector_norm(w))
    chk("双重量化后误差不比单层明显更差（< 1.5 倍 + 1%）", rel3 < rel * 1.5 + 0.01,
        "rel=%.4f rel3=%.4f" % (rel, rel3))

    print()
    print("=" * 90)
    print("T5 量化底座：读数确实变了，但变幅有限")
    print("=" * 90)
    torch.manual_seed(7)
    model2 = RopeToyLM(cfg).eval()
    with torch.no_grad():
        before = model2(input_ids=batch.input_ids).logits.float()
    man2 = declare(model2, name="toy")
    info = AQ.quantize_model_(model2, man2, block=64, double_quant=True)
    with torch.no_grad():
        after = model2(input_ids=batch.input_ids).logits.float()
    rel = float((after - before).norm() / before.norm())
    chk("量化底座让模型读数发生变化（>0）", rel > 0, "rel=%.4f" % rel)
    chk("变化幅度有限（< 0.5）", rel < 0.5, "rel=%.4f" % rel)
    chk("逐模块记账有量", info["summary"]["n_modules"] > 0, str(info["summary"]))
    chk("逐模块相对误差有量且有限",
        0 < info["summary"]["rel_err_median"] < 0.2, str(info["summary"]))

    print()
    print("=" * 90)
    print("T6 源码纪律")
    print("=" * 90)
    banned = ["bonsai", "qwen", "Qwen3", "gdn", "linear_attn", "self_attn",
              "down_proj", "up_proj", "gate_proj", "last64", "正文"]
    for fn in ("inner.py",):
        src = open(os.path.join(RUNTIME, "probes", fn), encoding="utf-8").read()
        hit = [b for b in banned if b in src]
        chk("%s 无模型专属记号" % fn, not hit, str(hit))

    print()
    print("=" * 90)
    if FAILED:
        print("RESULT: FAIL %d -> %s" % (len(FAILED), FAILED))
        return 1
    print("RESULT: ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
