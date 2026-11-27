#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""run_corpus_real.py -- ★ 在**真实训练集**上跑语料消费层（零 GPU）

**为什么要这一步**：语料消费层此前只在合成语料上验过，真实池从未走过 runtime 的通路。
本脚本让**真实训练集**进 runtime，产出与模型侧同构的 bundle，并用同一批判据求值。

**口径（与既有 `scripts/cpt_supply.py` 逐条对齐，才能交叉校验）**
  表 A = FINAL3 10,104 章｜表 B = FINAL3 + CPT v7 clean 2,718 窗
  评测 = `pool_compliant` 的 96 章，**正文取 FINAL3 里那一章的原文**（既有实现同款）
  LOO  = **章级**：扣掉「评测章自己」在 (ctx,target) 上的贡献
         （runtime 的 `supply_report`：`count(ctx,tgt) - chapter_count(ch,ctx,tgt) > 0`
           ≡ 既有实现的 `c = d[tgt] - o_tgt > 0`）
  n    = 2
  ⇒ 既有读数：LOO 供给率 FINAL3 **0.4551** → +CPT **0.7667**（增量 +31.16 pp）

**零 GPU、零生成、零训练**。

**本模块不是第二进程入口**（设计 §3.2 PY-8：Python 只有一个进程入口 = worker，由 ``atlas`` 调起）：
不解析 argv、没有 argparse。
这是**执行类**命令的函数形态（typed 入参 + 可调用函数）：命令行表面属于唯一的 ``atlas`` 二进制，落地形态是 worker op（``atlas`` ⇒ ``python/atlas_worker.py``）；待迁 op 清单见 ``work/ir_python_standard_20261101/retired/MANIFEST.md``。
调用形态：``main(RunCorpusRealArgs(...)) -> int``（int 是退出码语义：0 成功 / 非 0 明确失败）。
"""
import gc
import json
import os
from dataclasses import dataclass
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from atlas_runtime import paths as _paths      # noqa: E402  机器相关路径的唯一解析处

ROOT = str(_paths.project_root())
CPT = ROOT + '/work/cpt_clean'
CACHE = ROOT + '/work/corpus_tokens'


def _final3_pool() -> str:
    """FINAL3 池：由 ``paths.final3_pool()`` 解析（``ATLAS_FINAL3_POOL`` 可覆盖）。

    解析失败抛 ``MissingArtifact``（消息里带查过的位置）——不再回落旧账户路径。
    """
    return str(_paths.final3_pool())


def _rows_pool() -> str:
    """评测行集：由 ``paths.rows_path()`` 解析（``ATLAS_ROWS`` 可覆盖）。"""
    p = _paths.rows_path()
    if p is None:
        raise _paths.MissingArtifact('评测行集 rows_pool_compliant.jsonl',
                                     'ATLAS_ROWS', [])
    return str(p)


def _tokenizer_dir() -> str:
    """tokenizer：由 ``paths.tokenizer_dir()`` 解析（``ATLAS_TOKENIZER`` 可覆盖）。"""
    return str(_paths.tokenizer_dir())


#: kB → GiB 的整数换算因子（VmRSS 的单位改写，不是派生量）。
n_kb_per_gib = 1048576


def rss_gib():
    try:
        with open('/proc/self/status') as fh:
            for line in fh:
                if line.startswith('VmRSS:'):
                    n_kb = int(line.split()[1])
                    return n_kb / n_kb_per_gib
    except Exception:
        pass
    return float('nan')


def log(*a):
    print('[crr] ' + ' '.join(str(x) for x in a), flush=True)


def load_final3():
    """FINAL3：tokenize + 记 sample_id→章序号。缓存到磁盘（第二次跑表 B 不用重算）。"""
    from transformers import AutoTokenizer
    os.makedirs(CACHE, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(_tokenizer_dir())
    t0 = time.time()
    cp = CACHE + '/final3_tokens.json'
    cps = CACHE + '/final3_sids.json'
    if os.path.exists(cp) and os.path.exists(cps):
        fin = json.load(open(cp, encoding='utf-8'))
        sids = json.load(open(cps, encoding='utf-8'))
        log('FINAL3 读缓存：%d 章（%.0fs）' % (len(fin), time.time() - t0))
        return fin, sids
    fin, sids = [], []
    with open(_final3_pool(), encoding='utf-8') as fh:
        for i, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            fin.append(tok.encode(r.get('chosen') or '', add_special_tokens=False))
            sids.append(r.get('sample_id') or ("f%06d" % i))
            if (i + 1) % 2000 == 0:
                log('FINAL3 分词 %d 章（%.0fs，RSS %.1f GiB）' % (i + 1, time.time() - t0, rss_gib()))
    json.dump(fin, open(cp, 'w', encoding='utf-8'))
    json.dump(sids, open(cps, 'w', encoding='utf-8'))
    log('FINAL3 分词完成：%d 章（%.0fs）' % (len(fin), time.time() - t0))
    return fin, sids


def load_cpt(max_cpt=0):
    from transformers import AutoTokenizer
    os.makedirs(CACHE, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(_tokenizer_dir())
    t0 = time.time()
    cp = CACHE + '/cpt_tokens.json'
    if os.path.exists(cp):
        cpt = json.load(open(cp, encoding='utf-8'))
        log('CPT 读缓存：%d 窗' % len(cpt))
        return cpt
    cpt = []
    names = sorted(f for f in os.listdir(CPT) if f.endswith('.txt'))
    if max_cpt:
        names = names[:max_cpt]
    for j, fn in enumerate(names):
        cpt.append(tok.encode(open(os.path.join(CPT, fn), encoding='utf-8').read(),
                              add_special_tokens=False))
        if (j + 1) % 500 == 0:
            log('CPT 分词 %d/%d 窗（%.0fs，RSS %.1f GiB）' % (j + 1, len(names), time.time() - t0, rss_gib()))
    json.dump(cpt, open(cp, 'w', encoding='utf-8'))
    log('CPT 分词完成：%d 窗（%.0fs）' % (len(cpt), time.time() - t0))
    return cpt


def eval_sids():
    """评测行 id（与既有实现同款：rows_pool_compliant 的 'id' 字段）。"""
    cp = CACHE + '/eval_sids.json'
    if os.path.exists(cp):
        return set(json.load(open(cp, encoding='utf-8')))
    sids = []
    with open(_rows_pool(), encoding='utf-8') as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            sids.append(json.loads(line).get('id'))
    json.dump(sids, open(cp, 'w', encoding='utf-8'))
    log('评测行 id：%d 条' % len(sids))
    return set(sids)



@dataclass(frozen=True)
class RunCorpusRealArgs:
    """真实语料 ⇒ n-gram 表读数（纯 CPU；table 是语料选择子，由调用方给）。"""
    table: str
    out: str
    n: int
    max_cpt: int = 0


def main(a: RunCorpusRealArgs) -> int:

    from atlas_runtime.contract import Snapshot
    from atlas_runtime.corpus import CorpusBundleBuilder, CorpusRow

    t0 = time.time()
    fin, sids = load_final3()
    evs = eval_sids()
    cpt = load_cpt(a.max_cpt) if a.table == 'B' else []

    rows = []
    for i, toks in enumerate(fin):
        rows.append(CorpusRow(tokens=toks, chapter_id="FINAL3:%d" % i, sample_id=sids[i]))
    n_fin = len(rows)
    for j, toks in enumerate(cpt):
        rows.append(CorpusRow(tokens=toks, chapter_id="CPT:%d" % j, sample_id="c%06d" % j))
    log('表 %s：%d 章（FINAL3 %d + CPT %d）｜RSS %.1f GiB'
        % (a.table, len(rows), n_fin, len(rows) - n_fin, rss_gib()))

    # 评测行 = FINAL3 里 sample_id 命中的那些章（正文用 FINAL3 原文，chapter_id 对齐 ⇒ LOO 可精确扣除）
    ev_rows = []
    for i, s in enumerate(sids):
        if s in evs:
            ev_rows.append(CorpusRow(tokens=fin[i], chapter_id="FINAL3:%d" % i, sample_id=s))
    log('评测章：%d（对齐到 FINAL3 同一章）' % len(ev_rows))
    if not ev_rows:
        log('[crr] ★ 评测章匹配为 0 ⇒ sample_id 字段对不上，终止')
        return 2

    b = CorpusBundleBuilder(n=a.n, scopes=("train", "generalization"),
                             script="atlas_runtime.commands.run_corpus_real",
                             snapshot_id=os.path.basename(a.out))
    bundles = b.build(rows, eval_rows=ev_rows)
    log('bundle 产出 %d 个（RSS %.1f GiB，%.0fs）' % (len(bundles), rss_gib(), time.time() - t0))

    snap = Snapshot(a.out, os.path.basename(a.out),
                    {"model": "corpus:%s" % ("FINAL3" if a.table == "A" else "FINAL3+CPTv7"),
                     "table": a.table, "n_gram": a.n,
                     "n_chapters": len({r.chapter_id for r in rows}),
                     "n_eval_rows": len(ev_rows),
                     "note": "语料消费层：真实训练集进 runtime，产出与模型侧同构的 bundle"})
    for bb in bundles:
        snap.put(bb)
    snap.save()
    log('wrote %s' % os.path.join(a.out, 'manifest.json'))
    for bb in bundles:
        log('  %-36s %-12s scope=%-14s n=%-6s %s'
            % (bb.key, bb.unit, bb.caliber.scope, bb.caliber.n, bb.caliber.estimator))
    del b, rows, bundles
    gc.collect()
    log('DONE（%.0fs）' % (time.time() - t0))
