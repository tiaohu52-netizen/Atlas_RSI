#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tests/test_ngram_table.py -- n-gram 候选表 + 挂载（**纯 CPU，零 GPU**）

覆盖：
  T1 建表：键数 / 对数 / 计数（去重按 (ctx,nxt) 对 ⇒ 同一上下文的多个后继都保留）
  T2 查表：上下文 → 后继集合与次数
  T3 挂载：偏置**只**落在候选格上；非命中位置一个字节都不动
  T4 混合口径：lam=0 ⇒ logits 原样；lam=1 ⇒ 分布完全等于表（含 eps 兜底）
  T5 记账：位置数 / 命中数 / 真值在候选里 / 模型 argmax 在候选里
  T6 产物：落盘读回一致；同一语料两次建表 ⇒ 同一 digest（内容寻址）
  T7 槽：能挂到玩具模型的 lm_head 上，且挂上后模型的输出分布确实被改写
"""
from __future__ import annotations

import math
import os
import sys
import tempfile

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
RUNTIME = os.path.dirname(HERE)
PKG_PARENT = os.path.dirname(RUNTIME)
for _p in (RUNTIME, PKG_PARENT, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from atlas_runtime.ngram_table import (  # noqa: E402
    NgramTable, apply_guidance, plan_guidance)
from atlas_runtime.slots import NGramGuidanceSlot, SlotSpec  # noqa: E402

FAILED = []

ROWS = [[1, 2, 3], [2, 3, 4], [1, 2, 3, 5]]
IDS = [1, 2, 3, 4]
V = 6


def chk(name, cond, detail=""):
    if cond:
        print("  PASS  %s" % name)
    else:
        print("  FAIL  %s  %s" % (name, detail))
        FAILED.append(name)


def build():
    return NgramTable.build(ROWS, n=2, meta={"scope": "unit", "sources": ["unit"]})


def main() -> int:
    torch.manual_seed(3)

    # ---- T1 建表 ----
    t = build()
    chk("T1 键数=2", t.n_keys == 2, "实际 %d" % t.n_keys)
    chk("T1 对数=3（同一上下文的两个后继都保留）", t.n_pairs == 3, "实际 %d" % t.n_pairs)
    chk("T1 出现次数=4", t.n_occurrences == 4, "实际 %d" % t.n_occurrences)

    # ---- T2 查表 ----
    nxt, cnt = t.lookup([1, 2])
    chk("T2 lookup(1,2) → 后继 [3] 次数 [2]",
        list(nxt) == [3] and list(cnt) == [2], "实际 %s / %s" % (list(nxt), list(cnt)))
    nxt, cnt = t.lookup([2, 3])
    chk("T2 lookup(2,3) → 后继 [4,5]",
        sorted(int(x) for x in nxt) == [4, 5], "实际 %s" % list(nxt))
    nxt, cnt = t.lookup([9, 9])
    chk("T2 未命中 → 空", nxt.size == 0)

    # ---- T3 挂载：概率质量向候选集中（不是"只有候选格被改"）----
    #
    # 混合公式 new = (1−lam)·logits + lam·log q 对**所有**格都有贡献
    # （非候选的 q = eps/(V−|C|) 是个很小的常数），所以正确的判据是
    # **相对概率**：候选格的概率占比上升、非候选格下降。
    plan = plan_guidance(t, IDS)
    chk("T3 计划：位置 [1,2]", plan.positions == [1, 2], "实际 %s" % plan.positions)
    logits = torch.zeros(1, len(IDS), V)
    logits[0, 0, 0] = 5.0                     # 未命中位置：放一个大值好抓是否被动过
    logits[0, 3, 0] = 7.0                     # 位置 3 不在评测范围
    before = logits.clone()
    stats = apply_guidance(logits, [plan], lam=0.5, eps=1e-3)
    chk("T3 未命中位置 0 原样", torch.equal(logits[0, 0], before[0, 0]))
    chk("T3 范围外位置 3 原样", torch.equal(logits[0, 3], before[0, 3]))
    p_before = torch.softmax(before[0, 1], dim=-1)
    p_after = torch.softmax(logits[0, 1], dim=-1)
    chk("T3 候选格相对概率被抬高", float(p_after[3]) > float(p_before[3]),
        "%s vs %s" % (float(p_after[3]), float(p_before[3])))
    chk("T3 非候选格相对概率被压低", float(p_after[0]) < float(p_before[0]),
        "%s vs %s" % (float(p_after[0]), float(p_before[0])))
    chk("T3 概率质量向候选集中", float(p_after[3]) > float(p_after[0]))

    # ---- T4 混合口径 ----
    lg = torch.zeros(1, len(IDS), V)
    lg[0, 1, 0] = 1.0
    lg1 = lg.clone()
    apply_guidance(lg1, [plan], lam=0.0, eps=1e-3)
    chk("T4 lam=0 ⇒ logits 原样", torch.equal(lg1, lg))

    lg2 = lg.clone()
    apply_guidance(lg2, [plan], lam=1.0, eps=1e-3)
    q = torch.softmax(lg2[0, 1], dim=-1)
    expect_cand = 1.0 - 1e-3
    expect_other = 1e-3 / (V - 1)
    ok = abs(float(q[3]) - expect_cand) < 1e-6
    for c in range(V):
        if c == 3:
            continue
        ok = ok and abs(float(q[c]) - expect_other) < 1e-6
    chk("T4 lam=1 ⇒ 分布完全等于表（候选 (1-eps)，其余 eps/(V-|C|)）", ok,
        "实际 q=%s" % [round(float(x), 6) for x in q])

    # ---- T5 记账 ----
    chk("T5 位置数=2", stats["n_positions"] == 2, "实际 %s" % stats["n_positions"])
    chk("T5 命中数=2", stats["n_hit"] == 2, "实际 %s" % stats["n_hit"])
    chk("T5 真值在候选里=2", stats["n_truth_in"] == 2, "实际 %s" % stats["n_truth_in"])
    lg3 = torch.zeros(1, len(IDS), V)
    lg3[0, 1, 5] = 9.0          # 模型的 argmax 不在候选里
    lg3[0, 2, 4] = 9.0          # 位置 2 的 argmax 在候选里（4 ∈ {4,5}）
    st3 = apply_guidance(lg3, [plan], lam=0.5, eps=1e-3)
    chk("T5 模型 argmax 在候选里的计数=1", st3["n_model_in"] == 1, "实际 %s" % st3["n_model_in"])

    # ---- T6 产物：读回 + digest 稳定 ----
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "tbl")
        d1 = t.save(p)
        t2 = NgramTable.load(p + ".npz")
        chk("T6 读回后键数一致", t2.n_keys == t.n_keys)
        n2, c2 = t2.lookup([1, 2])
        chk("T6 读回后查表一致", list(n2) == [3] and list(c2) == [2])
        d2 = build().save(p)
        chk("T6 同一语料两次建表 ⇒ 同一 digest", d1 == d2, "%s vs %s" % (d1, d2))

    # ---- T7 槽：挂到玩具模型的 lm_head 上 ----
    class ToyLM(torch.nn.Module):
        def __init__(self, vocab=V):
            super().__init__()
            self.emb = torch.nn.Embedding(8, 4)
            self.lm_head = torch.nn.Linear(4, vocab)

        def forward(self, input_ids):
            class O:
                pass
            o = O()
            o.logits = self.lm_head(self.emb(input_ids))
            return o

    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "tbl")
        t.save(p)
        spec = SlotSpec(key="ngram.table", kind="ngram_table",
                        attach={"position_axis": "logits"}, effect="forward",
                        applies_at="inference", visible=["compose.hit"],
                        metric={"estimator": "unit"}, params={"table": p + ".npz",
                                                              "lam": 0.5, "eps": 1e-3})
        slot = NGramGuidanceSlot(spec)
        m = ToyLM()
        manifest = {"roles": {"lm_head": ["lm_head"]}}
        slot.attach(m, manifest)
        ids = torch.tensor([IDS], dtype=torch.long)
        with torch.no_grad():
            before = m(ids).logits.clone()
            slot.set_batch(ids)
            after = m(ids).logits.clone()
            slot.set_batch(None)
        chk("T7 挂上后模型输出分布被改写", not torch.equal(before, after))
        chk("T7 改写只发生在候选格",
            torch.equal(before[0, 0], after[0, 0]) and torch.equal(before[0, 3], after[0, 3]))
        slot.detach()

    print("\n%s" % ("全部通过" if not FAILED else "失败：%s" % ", ".join(FAILED)))
    return 0 if not FAILED else 1


if __name__ == "__main__":
    raise SystemExit(main())
