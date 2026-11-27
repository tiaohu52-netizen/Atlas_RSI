#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""atlas_runtime 自检（零 GPU，CPU，秒级）

验收的六条（对应目标）：
  T1 模型自己声明自己：角色表 / 参数量 / 前向方程 / 权重哈希 都有
  T2 角色判定不靠名字：MoE 的 router/expert 被认出来（router 名字里没有 gate_proj）
  T3 探针产出**自描述** bundle：轴 + 口径 + 溯源齐全，缺口径 ⇒ 拒收
  T4 判据是纯函数：同一 snapshot 两次求值结果完全一致
  T5 口径守卫：训练口径 ≠ 泛化口径 ⇒ 拒绝出数（不猜、不用默认值）
  T6 架构无关 + 换 checkpoint 零改代码：dense 与 MoE 跑同一套探针/判据；
     两个不同 snapshot 用**同一批判据**求值，判据代码一行不改
"""
import os
import sys
import tempfile

import numpy as np
import torch

PKG_PARENT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PKG_PARENT)

from atlas_runtime.contract import Bundle, Caliber, Criterion, Provenance, Snapshot
from atlas_runtime.criteria import builtins
from atlas_runtime.criteria.core import judge, judge_all
from atlas_runtime.declaration import declare, equation_text, role_table
from atlas_runtime.probes.base import Batch, ProbeContext, ProbeRegistry
from atlas_runtime.probes.readout import ReadoutProbe
from atlas_runtime.synth import dense_toy, moe_toy

FAILED = []


def chk(name, cond, detail=""):
    if cond:
        print("  PASS  %s" % name)
    else:
        print("  FAIL  %s  %s" % (name, detail))
        FAILED.append(name)


def make_batch(vocab=64, T=48, seed=0):
    torch.manual_seed(seed)
    ids = torch.randint(0, vocab, (1, T))
    tgt = torch.roll(ids, -1, dims=1)
    half = T // 2
    seg = torch.zeros(1, T, dtype=torch.long)
    seg[0, half:] = 1
    pos = torch.zeros(1, T, dtype=torch.bool)
    pos[0, half:] = True
    return Batch(sample_id="s0", input_ids=ids, target_ids=tgt, seg_ids=seg,
                 seg_names=["prompt", "body"], positions=pos,
                 extra={"rowset": "synth", "scope": "n/a"})


def run_probe(model, batch, sid="snap"):
    man = declare(model, name=type(model).__name__)
    reg = ProbeRegistry()
    reg.register(ReadoutProbe())
    ctx = ProbeContext(model, man, batch, device="cpu", snapshot_id=sid,
                       script="tests", model_hash=man.get("weight_hash", ""))
    bundles = reg.run(ctx)
    snap = Snapshot(tempfile.mkdtemp(), sid, {"model": type(model).__name__})
    for b in bundles:
        snap.put(b)
    snap.save()
    return man, snap


def main():
    print("=" * 90)
    print("T1/T2 声明层：角色表 / 前向方程 / 哈希 / MoE 角色")
    print("=" * 90)
    d = dense_toy()
    md = declare(d, name="dense")
    mo = moe_toy()
    mm = declare(mo, name="moe")
    chk("dense 角色含 attention-like", "attention-like" in md["roles"], str(list(md["roles"])))
    chk("dense 角色含 mlp-like", "mlp-like" in md["roles"])
    chk("dense 角色含 lm_head/embed-like", "lm_head" in md["roles"] and "embed-like" in md["roles"])
    chk("moe 角色含 moe-router", "moe-router" in mm["roles"], str(list(mm["roles"])))
    chk("moe 角色含 moe-expert", "moe-expert" in mm["roles"], str(list(mm["roles"])))
    chk("moe 的 expert 内部 mlp 仍判 mlp-like",
        any("mlp" in n for n in mm["roles"].get("mlp-like", [])))
    chk("权重哈希存在", bool(md.get("weight_hash")))
    chk("前向方程非空（模型自己声明的）", len(md.get("equations", [])) > 0)
    chk("方程文本含 attention 表达式", "Attn(" in equation_text(md))
    chk("moe 方程含 router", "router" in equation_text(mm))
    print(role_table(mm))

    print()
    print("=" * 90)
    print("T3 探针产出自描述 bundle")
    print("=" * 90)
    batch = make_batch()
    _, snap_d = run_probe(d, batch, "snap_dense")
    _, snap_m = run_probe(mo, batch, "snap_moe")
    chk("bundle 有 readout.hit", snap_d.has("readout.hit"))
    chk("bundle 有 readout.nll", snap_d.has("readout.nll"))
    chk("bundle 带口径（估计器/行集）",
        snap_d.get("readout.hit").caliber.estimator != "?" and
        snap_d.get("readout.hit").caliber.rowset != "?")
    chk("bundle 带溯源（脚本/快照）",
        snap_d.get("readout.hit").provenance.script == "tests" and
        snap_d.get("readout.hit").provenance.snapshot_id == "snap_dense")
    chk("分段 bundle 带段轴",
        snap_d.has("readout.seg_hit") and
        snap_d.get("readout.seg_hit").axes["segment"].labels == ["prompt", "body"])
    # 「缺口径」现在是明写的哨兵（`?`/0），不是靠 dataclass 缺省得到 —— 缺字段构造期就报错。
    undeclared = Caliber(estimator="?", rowset="?", n=0, aggregation="?", scope="n/a")
    bad = Bundle(key="x.y", value=np.zeros(3), caliber=undeclared, unit="probability")
    chk("缺口径的 bundle 被拒收", len(bad.validate()) > 0, str(bad.validate()))
    bad2 = Bundle(key="x.z", value=np.zeros(3), unit="wat",
                  caliber=Caliber(estimator="e", rowset="r", n=1,
                                  aggregation="mean_over_rows", scope="n/a"))
    chk("非法单位的 bundle 被拒收", len(bad2.validate()) > 0)

    print()
    print("=" * 90)
    print("T4 判据是纯函数（两次求值一致）")
    print("=" * 90)
    crits = builtins.all_criteria()
    by_key = {c.key: c for c in crits}
    c_hit = by_key["readout.hit"]
    j1 = judge(snap_d, c_hit)
    j2 = judge(snap_d, c_hit)
    chk("同一 snapshot 两次判决一致", j1.to_dict() == j2.to_dict())
    chk("读数型判据出数", j1.status == "ok" and isinstance(j1.value, float), j1.reason)

    print()
    print("=" * 90)
    print("T5 口径守卫：scope 不符 ⇒ 拒绝出数")
    print("=" * 90)
    b = snap_d.get("readout.hit")
    b.caliber.scope = "train"
    c = Criterion(key="t.scope", proposition="要求泛化口径的判据", inputs=["readout.hit"],
                  fn=lambda ctx: {"verdict": "x", "value": 1.0, "detail": ""},
                  requires={"scope": "generalization"})
    j = judge(snap_d, c)
    chk("口径不符 ⇒ rejected", j.status == "rejected", j.status + " " + j.reason)
    b.caliber.scope = "n/a"          # 还原（下面还要用这个 bundle）
    c2 = Criterion(key="t.missing", proposition="缺 bundle 的判据", inputs=["readout.nope"],
                   fn=lambda ctx: {"verdict": "x", "value": 1.0, "detail": ""})
    j2 = judge(snap_d, c2)
    chk("缺 bundle ⇒ rejected", j2.status == "rejected", j2.reason)

    print()
    print("=" * 90)
    print("T6 架构无关 + 换 checkpoint 零改代码")
    print("=" * 90)
    js_d = judge_all(snap_d, crits)
    js_m = judge_all(snap_m, crits)
    chk("同一批判据在 dense 上可求值", any(j.status == "ok" for j in js_d))
    chk("同一批判据在 MoE 上可求值（代码未改）", any(j.status == "ok" for j in js_m))
    hd = judge(snap_d, c_hit).value
    hm = judge(snap_m, c_hit).value
    chk("两个 snapshot 的命中读数不同（模型不同 ⇒ 状态不同）",
        abs(hd - hm) > 0, "%s vs %s" % (hd, hm))
    chk("MoE 的 router 被角色化（moe-router）", "moe-router" in mm["roles"], str(list(mm["roles"])))
    chk("MoE block 被识别（moe-block）", "moe-block" in mm["roles"], str(list(mm["roles"])))
    # 判据里不含任何架构专属记号
    src = open(os.path.join(PKG_PARENT, "atlas_runtime", "criteria", "builtins.py"),
               encoding="utf-8").read()
    banned = ["bonsai", "qwen", "Qwen3", "gdn", "linear_attn", "self_attn", "down_proj"]
    hit = [b for b in banned if b in src]
    chk("判据层无模型专属记号", not hit, str(hit))
    # 快照可重载
    snap_r = Snapshot.load(snap_d.root)
    chk("snapshot 存/取往返一致", set(snap_r.keys()) == set(snap_d.keys()))

    print()
    print("=" * 90)
    if FAILED:
        print("RESULT: FAIL %d -> %s" % (len(FAILED), FAILED))
        return 1
    print("RESULT: ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
