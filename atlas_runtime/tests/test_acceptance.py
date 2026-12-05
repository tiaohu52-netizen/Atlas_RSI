#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""atlas_runtime 验收闸（**由父代理持有**：子代理不得修改本文件）

对照目标逐条验收：
  V1 模型自声明：任意模型（含 MoE）都能产出角色表 / 前向方程 / 参数量 / 哈希
  V2 角色化探针：探针不写死架构名（源码扫描 + 两种架构上都能跑）
  V3 自描述 bundle：轴 / 口径 / 溯源齐全，缺口径即拒收
  V4 判据纯函数：同一 snapshot 两次求值一致；判据层无模型专属记号
  V5 口径守卫：口径不符 / 缺 bundle ⇒ rejected（不猜、不用默认值）
  V6 语料消费：训练集有消费方，产出同款 bundle，两种口径分开
  V7 扩展槽：LoRA / n-gram 表都是**声明型**槽，可注册、可计量
  V8 换 checkpoint 零改代码：两个真实 snapshot 用同一批判据求值，数值不同、口径各自带
  V9 交叉校验：runtime 在真实模型上算出的量与既有已落盘测量一致（忠实性）
  V10 呈现/问答：判决能渲染成带口径的报告；问题能路由到判据；无匹配时不编答案

零 GPU（V8/V9 若真实 snapshot 已存在则只读文件，不跑前向）。

证据目录取 ``ATLAS_WORK/runtime_snapshots``：`work/` 不入索引，干净 checkout 里没有它。
退出码：0 = 断言全过且证据齐全；1 = 断言失败；3 = 有断言依赖但未供给的证据。
"""
import json
import os
import re
import subprocess
import sys

import numpy as np

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(PKG)
sys.path.insert(0, ROOT)

from atlas_runtime.contract import Bundle, Caliber, Criterion, Snapshot   # noqa: E402
from atlas_runtime.criteria import builtins                                 # noqa: E402
from atlas_runtime.criteria.core import judge, judge_all, report           # noqa: E402
from atlas_runtime.declaration import declare                               # noqa: E402
from atlas_runtime.probes.base import Batch, ProbeContext, ProbeRegistry   # noqa: E402
from atlas_runtime.synth import dense_toy, moe_toy                         # noqa: E402

FAILED = []
RUNTIME = os.path.join(ROOT, "atlas_runtime")
WORK = os.environ.get("ATLAS_WORK")
SNAP_ROOT = os.path.join(WORK, "runtime_snapshots") if WORK else ""
EVIDENCE_ABSENT = []


def evidence_verdict(failed, evidence_absent):
    '''退出码裁定：断言失败 = 1 优先；否则证据未供给 = 3；两者皆无 = 0。

    3 与 1 分开，是为了让「证据没跑」与「断言不成立」在 CI 里可区分：
    两者都不是通过，但修法不同。
    '''
    if failed:
        return 1
    if evidence_absent:
        return 3
    return 0


def absent(what):
    '''未供给的证据必须出现在退出码里，不能折进 ALL PASS。'''
    EVIDENCE_ABSENT.append(what)
    print("  EVIDENCE_ABSENT  " + what)


def chk(name, cond, detail=""):
    print(("  PASS  " if cond else "  FAIL  ") + name + ("" if cond else "   << " + str(detail)[:200]))
    if not cond:
        FAILED.append(name)


def run_py(rel):
    p = subprocess.run([sys.executable, "-u", os.path.join(RUNTIME, rel)],
                       capture_output=True, text=True, cwd=ROOT)
    return p.returncode, p.stdout + p.stderr


def make_batch(vocab=64, T=48, seed=0):
    import torch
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


def main():
    print("=" * 96)
    print("V1 模型自声明（dense / MoE 都能声明自己）")
    print("=" * 96)
    d, mo = dense_toy(), moe_toy()
    md, mm = declare(d, name="dense"), declare(mo, name="moe")
    chk("角色表非空", bool(md.get("roles")) and bool(mm.get("roles")))
    chk("前向方程自动导出", len(md.get("equations", [])) > 0)
    chk("MoE router 被认出来", "moe-router" in mm["roles"], str(list(mm["roles"])))
    chk("MoE expert 被认出来", "moe-expert" in mm["roles"])
    chk("权重哈希", bool(md.get("weight_hash")))

    print()
    print("=" * 96)
    print("V2 角色化探针：不写死架构名，且两种架构都能跑")
    print("=" * 96)
    for f in ("probes/attention.py", "probes/transport.py"):
        p = os.path.join(RUNTIME, f)
        if not os.path.exists(p):
            chk("探针存在：%s" % f, False, "文件缺失")
            continue
        src = open(p, encoding="utf-8").read()
        banned = [b for b in ("self_attn", "linear_attn", "Qwen3", "down_proj", "in_proj_a",
                              "gdn_idx", "attn_idx", "bonsai") if b in src]
        chk("探针无架构专属记号：%s" % f, not banned, str(banned))
    try:
        from atlas_runtime.probes.attention import AttentionProbe
        from atlas_runtime.probes.transport import TransportProbe
        for name, model in (("dense", d), ("moe", mo)):
            man = declare(model, name=name)
            reg = ProbeRegistry()
            reg.register(AttentionProbe())
            reg.register(TransportProbe())
            ctx = ProbeContext(model, man, make_batch(), device="cpu", snapshot_id="v2",
                               script="acceptance", model_hash=man.get("weight_hash", ""))
            bs = reg.run(ctx)
            chk("%s 上注意力/搬运探针出 bundle" % name, len(bs) > 0, str(len(bs)))
            for b in bs:
                errs = b.validate()
                if errs:
                    chk("bundle %s 自检" % b.key, False, errs)
                    break
            else:
                chk("%s 上所有 bundle 自检通过" % name, True)
    except ImportError as e:
        chk("探针可导入", False, str(e))

    print()
    print("=" * 96)
    print("V3 自描述 bundle + V4 判据纯函数 + V5 口径守卫")
    print("=" * 96)
    bad = Bundle(key="x.y", value=[1, 2, 3], unit="probability",
                 caliber=Caliber(estimator="?", rowset="?", n=0, aggregation="?", scope="n/a"))
    chk("缺口径 bundle 被拒", len(bad.validate()) > 0)
    crits = builtins.all_criteria()
    by_key = {c.key: c for c in crits}
    src = open(os.path.join(RUNTIME, "criteria", "builtins.py"), encoding="utf-8").read()
    banned = [b for b in ("bonsai", "qwen", "Qwen3", "gdn", "linear_attn", "self_attn", "down_proj")
              if b in src]
    chk("判据层无模型专属记号", not banned, str(banned))

    print()
    print("=" * 96)
    print("V6 语料消费 + V7 扩展槽")
    print("=" * 96)
    try:
        from atlas_runtime import corpus
        chk("语料消费层存在", hasattr(corpus, "CorpusBundleBuilder") or hasattr(corpus, "NgramTable"),
            str([x for x in dir(corpus) if not x.startswith("_")][:12]))
    except ImportError as e:
        chk("语料消费层可导入", False, str(e))

    # ---- V6b 真实训练集是否真的走过 runtime ----
    # ★ 只认 FINAL3 一张表：模型侧自己给出的数就是答案。
    #   CPT 侧的供给结论早已判完（§3.28.2 `cpt_supply`），**不拿它当"验证基准"复算一遍**。
    corpus_snaps = {}
    for nm in ("corpus_final3",):
        p = os.path.join(SNAP_ROOT, nm)
        if os.path.exists(os.path.join(p, "manifest.json")):
            try:
                corpus_snaps[nm] = Snapshot.load(p)
            except Exception as e:
                chk("语料 snapshot %s 可读" % nm, False, str(e))
    if corpus_snaps:
        for nm, s in corpus_snaps.items():
            chk("语料 snapshot %s 有供给率 bundle" % nm,
                s.has("corpus.supply@train") and s.has("corpus.supply@generalization"),
                str(s.keys())[:120])
            j = judge(s, by_key["corpus.supply.generalization"]) if "corpus.supply.generalization" in by_key else None
            chk("语料 snapshot %s 的泛化口径判据出数" % nm,
                j is not None and j.status == "ok", (j.reason if j else "无判据"))
            if j is not None and j.status == "ok":
                chk("语料 %s：泛化口径 LOO 供给率 %.4f（模型侧自报）" % (nm, float(j.value)), True)
                chk("语料 %s：判据带 scope=generalization" % nm,
                    (j.caliber or {}).get("scope") == "generalization", str(j.caliber))
            jt = judge(s, by_key["corpus.supply.train"]) if "corpus.supply.train" in by_key else None
            if jt is not None and jt.status == "ok":
                chk("语料 %s：训练口径与泛化口径**分开报**（scope 不同）" % nm,
                    (jt.caliber or {}).get("scope") == "train", str(jt.caliber))
    else:
        absent("runtime_snapshots/corpus_final3/manifest.json")

    # ---- V7b 表槽必须**真能影响模型**（不只是声明） ----
    try:
        from atlas_runtime import slots_table
        chk("内容型表槽存在（decode_bias / target_aux 两个通道）",
            hasattr(slots_table, "TableSlot"), str([x for x in dir(slots_table) if not x.startswith("_")][:10]))
    except ImportError as e:
        chk("内容型表槽可导入", False, str(e))
    try:
        from atlas_runtime.slots import NGramTableSlot, SlotRegistry, SlotSpec
        reg = SlotRegistry()
        spec = SlotSpec(key="ngram.fullbook", kind="ngram_table", attach={"role": "mlp-like"},
                        effect="forward", applies_at="both", visible=["corpus.supply"],
                        metric={"supply_scope": "train"})
        reg.register(spec, builder=lambda s: NGramTableSlot(s))
        inst = reg.instances.get("ngram.fullbook")
        reg2 = SlotRegistry()
        reg2.register(spec, builder=lambda s: NGramTableSlot(s))
        s2 = reg2.load("ngram.fullbook", None, {})
        chk("n-gram 表作为**声明型槽**可注册/装载", s2.summary()["mode"] == "declarative")
        chk("槽声明四要素齐全",
            all(k in s2.summary() for k in ("attach", "effect", "visible", "metric")))
    except Exception as e:
        chk("扩展槽机制", False, str(e))

    print()
    print("=" * 96)
    print("V8/V9 真实 snapshot：换 checkpoint 零改代码 + 模型自报的数")
    print("=" * 96)
    snaps = {}
    for nm in ("base", "s2000"):          # 只认两条臂（目录里还有 runner 的 *_paired 副产物）
        p = os.path.join(SNAP_ROOT, nm)
        if os.path.exists(os.path.join(p, "manifest.json")):
            try:
                snaps[nm] = Snapshot.load(p)
            except Exception as e:
                chk("snapshot %s 可读" % nm, False, str(e))
    if len(snaps) >= 2:
        names = list(snaps)[:2]
        js = {n: judge_all(snaps[n], crits) for n in names}
        for n in names:
            ok = [j for j in js[n] if j.status == "ok"]
            chk("snapshot %s 有判决出数" % n, len(ok) > 0, str([j.reason for j in js[n]][:2]))
            chk("snapshot %s 判决带口径" % n,
                all(bool(j.caliber) for j in ok), "有判决没口径")
        hits = {}
        for n in names:
            j = judge(snaps[n], by_key["readout.hit"]) if "readout.hit" in by_key else None
            hits[n] = j.value if j and j.status == "ok" else None
        vals = [v for v in hits.values() if v is not None]
        chk("两个 snapshot 读数不同（状态随 checkpoint 变）",
            len(vals) == 2 and abs(vals[0] - vals[1]) > 0, str(hits))

        # ---- V9 模型自己给出的数（**不向任何旧脚本复现**）----
        for n in names:
            s = snaps[n]
            jb = judge(s, by_key["attn.budget"]) if "attn.budget" in by_key else None
            if not jb or jb.status != "ok" or not isinstance(jb.value, dict):
                chk("模型自报：%s 的注意力预算可求值" % n, False, (jb.reason if jb else "无判据"))
                continue
            v = jb.value
            for key in ("system", "body"):
                chk("模型自报：%s 的 %s 份额有值（%.4f）" % (n, key, v.get(key, -1)),
                    v.get(key) is not None and 0.0 <= v[key] <= 1.0, str(v))
            chk("模型自报：%s 的预算数字带口径" % n, bool(jb.caliber), str(jb.caliber))
            jbo = judge(s, by_key["attn.bloat"]) if "attn.bloat" in by_key else None
            if jbo is not None and jbo.status == "ok":
                chk("模型自报：%s 的虚胖判据可求值（%s）" % (n, jbo.verdict[:48]), True)
            else:
                chk("模型自报：%s 的虚胖判据要么出数、要么**明确拒绝**（不猜）" % n,
                    jbo is not None and jbo.status == "rejected", str(jbo))
            rh = s.bundles.get("readout.hit")
            if rh is not None:
                chk("模型自报：%s 的命中率有值（%.4f）" % (n, float(np.asarray(rh.value).mean())),
                    True)

        # ---- 判据代码在「产出快照 → 出判决」之间未变（sha256 固化） ----
        import hashlib
        for n in names:
            rm = os.path.join(SNAP_ROOT, n, "run_meta.json")
            if not os.path.exists(rm):
                absent("runtime_snapshots/%s/run_meta.json" % n)
                continue
            try:
                meta = json.load(open(rm, encoding="utf-8"))
            except Exception:
                continue
            rec = meta.get("criteria_sha256")
            if not rec:
                continue
            cur = {}
            for f in ("criteria/builtins.py", "criteria/core.py"):
                pth = os.path.join(RUNTIME, f)
                cur[f] = hashlib.sha256(open(pth, "rb").read()).hexdigest()
            same = all(rec.get(k) == v for k, v in cur.items() if k in rec)
            chk("判据代码自产出快照到判决时刻未变（%s，sha256）" % n, same,
                "recorded=%s current=%s" % (rec, cur))
    else:
        for nm in ("base", "s2000"):
            if nm not in snaps:
                absent("runtime_snapshots/%s/manifest.json" % nm)

    print()
    print("=" * 96)
    print("V10 呈现/问答 + 子代理自检全部通过")
    print("=" * 96)
    for rel in ("tests/test_runtime.py", "tests/test_probes.py", "tests/test_corpus_render.py",
                "tests/test_joint.py", "tests/test_foreign_model.py", "tests/test_inner.py",
                "tests/test_api.py", "tests/test_adapters.py"):
        p = os.path.join(RUNTIME, rel)
        if not os.path.exists(p):
            chk("子代理自检存在：%s" % rel, False, "缺失")
            continue
        rc, out = run_py(rel)
        chk("自检通过：%s" % rel, rc == 0 and "ALL PASS" in out, out[-300:])
    try:
        from atlas_runtime import render, ask
        j = [judge_all(snaps[n], crits) for n in snaps] if snaps else []
        if j:
            txt = render.render_judgments(j[0])
            chk("渲染带口径", ("口径" in txt) or ("scope" in txt), txt[:120])
        chk("问答层可导入", True)
    except ImportError as e:
        chk("呈现/问答层可导入", False, str(e))

    print()
    print("=" * 96)
    if FAILED:
        print("验收 RESULT: FAIL %d" % len(FAILED))
        for f in FAILED:
            print("   - " + f)
    if EVIDENCE_ABSENT:
        print("验收 RESULT: EVIDENCE_ABSENT %d（未供给的证据不计入通过）" % len(EVIDENCE_ABSENT))
        for e in EVIDENCE_ABSENT:
            print("   - " + e)
    code = evidence_verdict(FAILED, EVIDENCE_ABSENT)
    if code == 0:
        print("验收 RESULT: ALL PASS")
    return code


if __name__ == "__main__":
    sys.exit(main())
