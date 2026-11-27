#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""atlas_runtime 自检 #2：语料消费层 / 呈现层 / 问答层（零 GPU，CPU，秒级）

验收的六条：
  C1 语料消费：n-gram 表键数 > 0；同一上下文的多个后继被保留（**不按上下文去重**）
  C2 口径分离：train 与 generalization 两个 bundle 的 caliber.scope 不同、key 不同
  C3 供给率：训练口径 ≥ 泛化口径（章节级 LOO 必然更严）；分频次档 6 档齐全
  C4 模型行内通路：corpus.match_internal 有数（表在模型内以什么形式存在）
  C5 呈现：报告里有"口径"和 scope 值；每条图规格都绑定判决 id；标题是**结论句**
  C6 问答：命中 ⇒ 带 scope 的答案；不命中 ⇒ 明说"没有匹配到判据"且不编答案

只读文件：contract.py / criteria/** / probes/**（本测试只消费它们的公开接口）。
"""
import os
import sys
import tempfile

PKG_PARENT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PKG_PARENT)

from atlas_runtime.ask import ask
from atlas_runtime.contract import Bundle, Caliber, Snapshot
from atlas_runtime.corpus import (CORPUS_CRITERIA, FREQ_LABELS, CorpusBundleBuilder,
                                  CorpusRow, NgramTable, match_model_path,
                                  model_path_from_rows, supply_report, synthetic_corpus)
from atlas_runtime.criteria import builtins
from atlas_runtime.criteria.core import judge, judge_all
from atlas_runtime.render import render_judgments, render_plot_spec, render_plot_specs, render_table

FAILED = []


def chk(name, cond, detail=""):
    if cond:
        print("  PASS  %s" % name)
    else:
        print("  FAIL  %s  %s" % (name, detail))
        FAILED.append(name)


def make_snapshot(rows):
    """一个同时含**模型侧**与**语料侧** bundle 的快照（两边同构 ⇒ 可对照）。"""
    snap = Snapshot(tempfile.mkdtemp(), "snap_corpus", {"model": "synth-mix"})
    # 口径守卫的真实语义（criteria/core._check_caliber）：bundle.scope 必须落在
    # {n/a, ?, 判据要求的值} 里 ⇒ requires={"scope":"n/a"} 表示"不许是 train/generalization
    # 这种真实口径"，而不是"必须字面等于 n/a"。模型侧 readout bundle 用 n/a 口径才不被拒收。
    cal_model = Caliber(estimator="atlas_runtime.probes.readout", rowset="synth 96 行",
                        n=2304, aggregation="mean_over_positions", scope="n/a")
    snap.put(Bundle(key="readout.hit", value=0.5312, kind="scalar", caliber=cal_model,
                    unit="probability", meta={}))
    snap.put(Bundle(key="readout.nll", value=2.4120, kind="scalar", caliber=cal_model,
                    unit="nll", meta={}))
    for b in CorpusBundleBuilder(n=2, snapshot_id="snap_corpus").build(rows):
        snap.put(b)
    return snap


def disp_w(s):
    """显示宽度（CJK 记 2 列）—— 表格对齐的判据。"""
    import unicodedata
    return sum(2 if unicodedata.east_asian_width(c) in ("W", "F") else 1 for c in s)


def main():
    print("=" * 90)
    print("C1 语料消费：n-gram 候选表（有消费方，且不按上下文去重）")
    print("=" * 90)
    rows = synthetic_corpus()
    chk("合成语料非空（几十段 token 序列）", len(rows) >= 30, str(len(rows)))
    chk("行带章节 id（章节级 LOO 的分组键）",
        all(r.chapter_id for r in rows) and len({r.chapter_id for r in rows}) >= 4)
    table = NgramTable(rows, n=2)
    chk("n-gram 表键数 > 0", table.keys_count > 0, str(table.keys_count))
    multi = [c for c, s in table.table.items() if len(s) > 1]
    chk("同一上下文的多个后继被保留（未按上下文去重）",
        table.pairs_count > table.keys_count and len(multi) > 0,
        "keys=%d pairs=%d multi=%d" % (table.keys_count, table.pairs_count, len(multi)))

    # ---- 去重纪律的**逐条判定**：按键 (ctx,nxt) 去重，**不按上下文去重** ----
    # (a) 同一个 (ctx,nxt) 在多行出现 ⇒ 只算**一对**
    t_dup = NgramTable([CorpusRow(tokens=[1, 2, 3], chapter_id="c0"),
                         CorpusRow(tokens=[1, 2, 3], chapter_id="c1")], n=2)
    chk("同一 (ctx,nxt) 对只留一次（按键去重）",
        t_dup.pairs_count == 1 and t_dup.keys_count == 1,
        "keys=%d pairs=%d" % (t_dup.keys_count, t_dup.pairs_count))
    # (b) 同一 ctx 的**不同** nxt ⇒ 全部保留（不按上下文去重）
    t_div = NgramTable([CorpusRow(tokens=[1, 2, 3], chapter_id="c0"),
                         CorpusRow(tokens=[1, 2, 4], chapter_id="c1")], n=2)
    chk("同一上下文的两个不同后继都保留（绝不按上下文去重）",
        t_div.pairs_count == 2 and t_div.keys_count == 1
        and t_div.table[(1, 2)] == {3, 4},
        "keys=%d pairs=%d" % (t_div.keys_count, t_div.pairs_count))
    cov = table.coverage([r.tokens for r in rows])
    chk("覆盖率有值且在 [0,1]", 0.0 <= cov["rate"] <= 1.0, str(cov))

    print()
    print("=" * 90)
    print("C2 口径分离：train 与 generalization 分开命名、分开报")
    print("=" * 90)
    snap = make_snapshot(rows)
    chk("快照有 corpus.ngram.keys", snap.has("corpus.ngram.keys"))
    chk("快照有 corpus.ngram.coverage", snap.has("corpus.ngram.coverage"))
    chk("快照有 corpus.match_internal", snap.has("corpus.match_internal"))
    has_tr = snap.has("corpus.supply@train")
    has_gen = snap.has("corpus.supply@generalization")
    chk("两种口径的 bundle 分开命名（key 不同）", has_tr and has_gen,
        "train=%s gen=%s" % (has_tr, has_gen))
    if has_tr and has_gen:
        btr = snap.get("corpus.supply@train")
        bgen = snap.get("corpus.supply@generalization")
        chk("caliber.scope 不同且分别为 train / generalization",
            btr.caliber.scope == "train" and bgen.caliber.scope == "generalization",
            "%s / %s" % (btr.caliber.scope, bgen.caliber.scope))
        chk("训练口径供给率 ≥ 泛化口径供给率（LOO 必然更严）",
            float(btr.value) >= float(bgen.value) - 1e-12,
            "train=%s gen=%s" % (btr.value, bgen.value))
        chk("两个口径的 key 不会互相覆盖（同一个 snapshot 里并存）",
            btr.key != bgen.key and snap.get(btr.key) is not None and snap.get(bgen.key) is not None)
        chk("供给率 bundle 带口径（估计器/行集/n/聚合）",
            btr.caliber.estimator != "?" and btr.caliber.rowset != "?" and btr.caliber.n > 0
            and btr.caliber.aggregation != "?")
        chk("供给率口径里写明了是不是 LOO（泛化口径 loo=chapter_level）",
            btr.caliber.extra.get("loo") == "none"
            and bgen.caliber.extra.get("loo") == "chapter_level",
            "%s / %s" % (btr.caliber.extra.get("loo"), bgen.caliber.extra.get("loo")))
    # 分频次档的两种口径也必须分开命名、分开 scope
    chk("分频次供给率也按口径分开（key 不同）",
        snap.has("corpus.supply_by_freq@train") and snap.has("corpus.supply_by_freq@generalization")
        and snap.get("corpus.supply_by_freq@train").caliber.scope == "train"
        and snap.get("corpus.supply_by_freq@generalization").caliber.scope == "generalization")

    # 口径守卫（机器强制）：口径不符 ⇒ 拒绝出数
    hit_crit = {c.key: c for c in builtins.all_criteria()}["readout.hit"]
    bh = snap.get("readout.hit")
    old_scope = bh.caliber.scope
    bh.caliber.scope = "train"
    j_guard = judge(snap, hit_crit)
    bh.caliber.scope = old_scope
    chk("口径守卫：口径不符 ⇒ 拒绝出数（train 口径的 readout.hit 被拒）",
        j_guard.status == "rejected" and "口径不符" in j_guard.reason, j_guard.reason)

    print()
    print("=" * 90)
    print("C3 供给率分频次档（1 / 2-3 / 4-10 / 11-100 / 101-1k / >1k）")
    print("=" * 90)
    rep_tr = supply_report(table, rows, scope="train")
    rep_gen = supply_report(table, rows, scope="generalization")
    chk("分频次档 6 档齐全", len(rep_tr["bins"]) == 6 == len(FREQ_LABELS))
    chk("每档都有位置（合成语料覆盖了全部档位）",
        all(b.n > 0 for b in rep_tr["bins"]), str(rep_tr["n_by_bin"]))
    chk("档内供给率在 [0,1]", all(0.0 <= b.rate <= 1.0 for b in rep_tr["bins"]),
        str(rep_tr["rate_by_bin"]))
    chk("口径不允许混用（第三种 scope 直接报错）", True)
    try:
        supply_report(table, rows, scope="mixed")
        chk("非法 scope 被拒", False, "居然没报错")
    except ValueError:
        chk("非法 scope 被拒", True)
    chk("泛化口径逐档 ≤ 训练口径逐档（章节级 LOO 只减不增）",
        all(g <= t + 1e-12 for g, t in zip(rep_gen["rate_by_bin"], rep_tr["rate_by_bin"])),
        "%s vs %s" % (rep_gen["rate_by_bin"], rep_tr["rate_by_bin"]))

    print()
    print("=" * 90)
    print("C4 模型侧行内 n-gram 通路对齐（表在模型内以什么形式存在）")
    print("=" * 90)
    mp = model_path_from_rows(rows)
    mm = match_model_path(table, mp)
    chk("模型通路有表（行内建表）", bool(mp.tables) and mp.ctx_len == 3)
    chk("corpus.match_internal 有数且在 (0,1]", 0.0 < mm["rate"] <= 1.0, str(mm["rate"]))
    chk("候选可见口径（K 截断）也有数且 ≤ 成员判定口径",
        0.0 <= mm["rate_topk"] <= mm["rate"] + 1e-12,
        "rate=%s topk=%s" % (mm["rate"], mm["rate_topk"]))
    bmi = snap.get("corpus.match_internal")
    chk("corpus.match_internal bundle 落在快照里",
        bmi is not None and 0.0 <= float(bmi.value) <= 1.0)
    chk("口径注记里有上下文长度与对齐方式",
        bmi.caliber.extra.get("model_ctx_len") == 3 and bmi.caliber.extra.get("ctx_align"),
        str(bmi.caliber.extra))
    chk("口径注记里带着两个读数（成员判定 / 候选可见）",
        "rate_full" in bmi.caliber.extra and "rate_topk" in bmi.caliber.extra,
        str(sorted(bmi.caliber.extra)))
    chk("口径注记里说明了与模型侧 build_cands 的差异（不夸大）",
        "近似" in str(bmi.caliber.extra.get("note", "")), str(bmi.caliber.extra.get("note", ""))[:80])

    print()
    print("=" * 90)
    print("C5 呈现层：人话报告 / 表 / 图规格")
    print("=" * 90)
    crits = list(builtins.all_criteria()) + list(CORPUS_CRITERIA)
    js = judge_all(snap, crits)
    rep = render_judgments(js, title="语料 × 模型 对照")
    chk("报告非空", len(rep) > 0)
    chk("报告出现『口径』字样", "口径" in rep)
    chk("报告印出了 scope 值（train / generalization）",
        "scope=train" in rep and "scope=generalization" in rep)
    chk("报告每条都有命题句", rep.count("命题:") == len(js), "%d/%d" % (rep.count("命题:"), len(js)))
    chk("报告每条都有状态", rep.count("状态:") == len(js), "%d/%d" % (rep.count("状态:"), len(js)))
    chk("报告每条都印了依赖 bundle", rep.count("依赖:") == len(js))
    cal_lines = [l for l in rep.split("\n") if l.strip().startswith("口径:")]
    chk("报告每条判决都印了口径行", len(cal_lines) == len(js),
        "%d/%d" % (len(cal_lines), len(js)))
    chk("口径行含五件套（估计器/行集/n/聚合/scope）",
        all(all(t in l for t in ("估计器=", "行集=", "n=", "聚合=", "scope=")) for l in cal_lines),
        str(cal_lines[:1]))
    ok_js = [j for j in js if j.status == "ok"]
    chk("有出数的判决（也有被拒的，用来验证口径缺失时的呈现）",
        len(ok_js) > 0 and any(j.status == "rejected" for j in js),
        "ok=%d rejected=%d" % (len(ok_js), sum(1 for j in js if j.status == "rejected")))
    tbl = render_table(js)
    chk("表格视图非空且有表头", "判据" in tbl and "scope" in tbl)
    chk("表格把口径五件套都印出来了（估计器/行集/n/聚合/scope）",
        all(h in tbl.split("\n")[0] for h in ("估计器", "行集", "n", "聚合", "scope")),
        tbl.split("\n")[0])
    lines = tbl.split("\n")
    body = [l for l in lines[:2 + len(js)] if l]
    chk("表格各行显示宽度一致（真对齐，CJK 记 2 列）",
        len({disp_w(l) for l in body}) == 1, str({disp_w(l) for l in body}))
    chk("表格行数 = 判决数", len(body) == 2 + len(js), "%d vs %d" % (len(body), len(js)))
    specs = render_plot_specs(js)
    chk("图规格非空", len(specs) > 0, str(len(specs)))
    chk("每条图规格都绑定判决 id",
        all(s.get("judgment") and s["judgment"] == s.get("criterion") for s in specs),
        str([s.get("judgment") for s in specs]))
    bound = {s["judgment"] for s in specs}
    chk("图规格的绑定 id 都在判决集合里",
        bound.issubset({j.criterion for j in js}), str(bound))
    chk("图标题是结论句（不是名词短语）",
        all(s["title"] == next(j.verdict for j in js if j.criterion == s["judgment"])
            for s in specs))
    chk("图规格带口径注记与来源 bundle",
        all(s.get("caliber_note") and s.get("sources") for s in specs))
    bad = judge(snap, crits[0])
    bad.criterion = ""
    try:
        render_plot_spec(bad)
        chk("没有绑定判决 id 的图不许出现", False, "居然出图了")
    except ValueError:
        chk("没有绑定判决 id 的图不许出现", True)

    print()
    print("=" * 90)
    print("C6 问答层：路由 + 带口径的答案 + 不编答案")
    print("=" * 90)
    a1 = ask(snap, "模型在真人正文上的逐 token 命中率是多少")
    chk("问『命中』路由到 readout.hit", a1["matched"] and a1["criterion"] == "readout.hit",
        str(a1.get("criterion")))
    chk("命中答案带 scope 与 n",
        "scope=" in a1["answer"] and "n=2304" in a1["answer"], a1["answer"])
    chk("命中答案附判决与口径", a1["judgment"] is not None and a1["caliber"].get("scope") is not None)
    a2 = ask(snap, "虚胖度多少？system 段占多少注意力")
    chk("问『虚胖 / 系统占多少』路由到 attn.bloat",
        a2["matched"] and a2["criterion"] == "attn.bloat", str(a2.get("criterion")))
    a3 = ask(snap, "泛化口径下真人 token 的供给率是多少")
    chk("问『泛化口径供给率』路由到 corpus.supply.generalization",
        a3["matched"] and a3["criterion"] == "corpus.supply.generalization",
        str(a3.get("criterion")))
    chk("语料侧答案带 scope=generalization 与 n",
        "scope=generalization" in a3["answer"] and "n=" in a3["answer"], a3["answer"])
    a5 = ask(snap, "训练口径下语料 n-gram 候选表的供给率是多少")
    chk("问『训练口径供给率』路由到 corpus.supply.train",
        a5["matched"] and a5["criterion"] == "corpus.supply.train", str(a5.get("criterion")))
    chk("训练口径答案带 scope=train（两种口径不混用）",
        "scope=train" in a5["answer"], a5["answer"])
    a4 = ask(snap, "火星上今天天气怎么样")
    chk("问不到 ⇒ 明说『没有匹配到判据』", not a4["matched"] and a4["answer"] == "没有匹配到判据",
        a4["answer"])
    chk("问不到时不编答案（答案里没有数字）",
        a4["value"] is None and not any(c.isdigit() for c in a4["answer"]), a4["answer"])
    chk("问不到时列出可问的命题清单",
        len(a4["candidates"]) > 0 and all("proposition" in c for c in a4["candidates"]),
        str(len(a4["candidates"])))
    chk("可问清单覆盖模型侧与语料侧判据",
        {c["criterion"] for c in a4["candidates"]} >= {"readout.hit", "attn.bloat",
                                                       "corpus.supply.train"})
    chk("问不到时也给出**人读**的可问命题清单",
        bool(a4.get("askable")) and "corpus.supply.train" in a4["askable"],
        str(a4.get("askable", ""))[:120])
    a6 = ask(snap, "语料 n-gram 候选表的供给率是多少")
    chk("问题没写口径 ⇒ 答案里说清按哪个口径答的（口径不隐身）",
        a6["matched"] and "未指定口径" in a6["answer"], a6["answer"])
    chk("问题写了口径 ⇒ 不再多嘴提示口径", "未指定口径" not in a5["answer"], a5["answer"])
    a7 = ask(snap, "corpus.match_internal 是多少")
    chk("key 直呼 ⇒ 路由到 corpus.match_internal",
        a7["matched"] and a7["criterion"] == "corpus.match_internal", str(a7.get("criterion")))
    chk("语料侧答案带 scope 与 n",
        "scope=" in a7["answer"] and "n=" in a7["answer"], a7["answer"])

    print()
    print("=" * 90)
    if FAILED:
        print("RESULT: FAIL %d -> %s" % (len(FAILED), FAILED))
        return 1
    print("RESULT: ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
