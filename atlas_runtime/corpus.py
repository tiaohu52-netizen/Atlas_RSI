"""atlas_runtime.corpus -- **语料消费层**：训练集不是"数据"，它有消费方

**主张**：语料（训练集）喂进来必须产出**和模型侧同构的量**（都是 bundle），
这样才能做「模型 × 数据」的 E/D/Δ 三方对照。语料侧没有 bundle ⇒ 无法对照。

消费方（全部零 GPU、纯 CPU、零生成）：
  * ``NgramTable``        语料侧 n-gram 候选表（上下文 n 元组 → 后继 token 集合）
  * ``supply_report``     供给率（训练口径 = 无 LOO；泛化口径 = 章节级 LOO）★两种口径分开报
  * ``match_model_path``  语料候选表 × 模型侧行内 n-gram 通路 ⇒ ``corpus.match_internal``
  * ``CorpusBundleBuilder`` 一个入口：rows + n + 口径 ⇒ List[Bundle]

★ **去重纪律**：建表时**按键去重**（同一 (ctx, nxt) 对只留一次）；
  **绝不按上下文去重** —— 同一上下文下的多个不同后继 = 真人"同一处境写出了不同的句子"
  = 创作多样性；抹掉它，表就退化成 one-hot（这正是 ng_what.py 里的对照基准）。

★ **口径纪律**：训练口径（train）与泛化口径（generalization = 章节级 LOO）
  **分开命名、分开报、分开存**，不许混用；判据靠 caliber.scope 把关（口径不符 ⇒ 拒绝出数）。

新增 bundle key：
  corpus.ngram.keys                键数（唯一上下文数）              scope=n/a
  corpus.ngram.pairs               去重后的 (ctx,nxt) 对数          scope=n/a
  corpus.ngram.coverage            位置覆盖率（能在表里找到后继）    scope=n/a
  corpus.supply@train              训练口径供给率                    scope=train
  corpus.supply@generalization     泛化口径（章节级 LOO）供给率      scope=generalization
  corpus.supply_by_freq@train      分频次档供给率                    scope=train
  corpus.supply_by_freq@generalization  分频次档供给率               scope=generalization
  corpus.match_internal            模型行内通路覆盖语料候选的比例    scope=n/a
                                  （value = 成员判定口径；
                                    caliber.extra.rate_topk = 候选可见口径（K 截断））
"""
from __future__ import annotations
from . import data_tables, ir_eval

import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple


from .contract import Axis, Bundle, Caliber, Criterion, Provenance
from .criteria.core import EvalCtx
from . import paths

# 频次分档（与既有 ng_fact.py 口径一致：真人 token 在语料里的单字频次）
FREQ_BINS: Tuple[Tuple[int, int], ...] = ((1, 1), (2, 3), (4, 10), (11, 100),
                                           (101, 1000), (1001, 10 ** 9))
FREQ_LABELS = data_tables.ref("protocol_tables", "corpus.freq_labels", kind="tuple")

# 真实语料池（**可选参数**；自检绝不读它 —— 太重）
# 路径不写死：默认值在调用时由 paths.final3_pool() 解析（可用 ATLAS_FINAL3_POOL 覆盖）。

SCOPES = ("train", "generalization")


def freq_bin_index(freq: int) -> int:
    """频次 → 档位下标（越界落到最后一档）。"""
    for i, (lo, hi) in enumerate(FREQ_BINS):
        if lo <= freq <= hi:
            return i
    return len(FREQ_BINS) - 1


def supply_key(scope: str, by_freq: bool = False) -> str:
    """供给率 bundle 的 key（**按口径分开命名**：两种口径绝不共用一个 key）。"""
    if scope not in SCOPES:
        raise ValueError("scope 只能是 %s（两种口径必须分开命名、分开报）" % (SCOPES,))
    return "corpus.supply_by_freq@%s" % scope if by_freq else "corpus.supply@%s" % scope


# --------------------------------------------------------------------------- 行
@dataclass
class CorpusRow:
    """一行语料：一段 token 序列 + 章节 id（+ 可选段轴）。

    chapter_id 是**章节级 LOO 的分组键**：查表时排除"评测行自己所在章节"的全部贡献。
    """
    tokens: List[int]
    chapter_id: str = "ch000"
    sample_id: str = ""
    seg_ids: Optional[List[int]] = None
    seg_names: List[str] = field(default_factory=list)


# --------------------------------------------------------------------------- n-gram 表
class NgramTable:
    """语料侧 n-gram 候选表：上下文 n 元组 → 后继 token 集合。

    构造时**按键去重**（同一 (ctx, nxt) 对只留一次）；
    **不按上下文去重**（同一 ctx 的多个后继全部保留 = 创作多样性）。
    """

    def __init__(self, rows: Sequence[CorpusRow], n: int = 2,
                 track_chapters: Optional[Set[str]] = None):
        if int(n) < 1:
            raise ValueError("n 必须 >= 1")
        self.n = int(n)
        self.rows = list(rows)
        self.pairs: Dict[Tuple[int, ...], Dict[int, int]] = {}          # ctx -> {nxt: 次数}
        # 章级副本**只跟踪需要的章**（LOO 只扣评测章自己的贡献）⇒
        # 真实语料（万章级）时不必把整张表复制一遍
        self.track_chapters: Optional[Set[str]] = (set(track_chapters)
                                                  if track_chapters is not None else None)
        self.chapter_pairs: Dict[str, Dict[Tuple[int, ...], Dict[int, int]]] = {}
        self.token_freq: Counter = Counter()
        self.n_occurrences = 0
        self._table: Optional[Dict[Tuple[int, ...], Set[int]]] = None
        self._build()

    # ---- 建表 ----
    def _build(self) -> None:
        n = self.n
        for row in self.rows:
            toks = [int(t) for t in row.tokens]
            self.token_freq.update(toks)
            track = (self.track_chapters is None) or (row.chapter_id in self.track_chapters)
            cpairs = self.chapter_pairs.setdefault(row.chapter_id, {}) if track else None
            for i in range(n, len(toks)):
                ctx = tuple(toks[i - n:i])
                nxt = toks[i]
                d = self.pairs.setdefault(ctx, {})
                d[nxt] = d.setdefault(nxt, 0) + 1
                if cpairs is not None:
                    cd = cpairs.setdefault(ctx, {})
                    cd[nxt] = cd.setdefault(nxt, 0) + 1
                self.n_occurrences += 1

    # ---- 视图 ----
    @property
    def table(self) -> Dict[Tuple[int, ...], Set[int]]:
        """ctx → 后继集合。**同一 ctx 的多个后继全部保留**（不按上下文去重）。"""
        if self._table is None:
            self._table = {ctx: set(d) for ctx, d in self.pairs.items()}
        return self._table

    @property
    def keys_count(self) -> int:
        """键数 = 唯一上下文（n 元组）数。"""
        return len(self.pairs)

    @property
    def pairs_count(self) -> int:
        """去重后的 (ctx, nxt) 对数（≥ 键数 ⇒ 说明保留了同上下文的多个后继）。"""
        return sum(len(d) for d in self.pairs.values())

    def successors(self, ctx: Sequence[int]) -> Set[int]:
        return self.table.get(tuple(int(c) for c in ctx), set())

    def count(self, ctx: Sequence[int], nxt: int) -> int:
        return self.pairs.get(tuple(int(c) for c in ctx), {})[int(nxt)]

    def chapter_count(self, chapter_id: str, ctx: Sequence[int], nxt: int) -> int:
        return self.chapter_pairs.get(chapter_id, {}).get(tuple(int(c) for c in ctx), {})[int(nxt)]

    # ---- 覆盖率 ----
    def coverage(self, seqs: Sequence[Sequence[int]]) -> dict:
        """给定一批 token 序列，有多少位置能在表里找到后继。

        返回：n（被评测位置数）/ hit（能找到后继的位置数）/ rate
              / target_hit / target_rate（更严：真人 token 本身就在后继里）
        """
        n = self.n
        tot = hit = tgt = 0
        for s in seqs:
            toks = [int(t) for t in s]
            for i in range(n, len(toks)):
                ctx = tuple(toks[i - n:i])
                d = self.pairs.get(ctx)
                tot += 1
                if d:
                    hit += 1
                    if toks[i] in d:
                        tgt += 1
        return {"n": tot, "hit": hit,
                "rate": (ir_eval.ratio_of(hit, tot, "count") if tot else float("nan")),
                "target_hit": tgt,
                "target_rate": (ir_eval.ratio_of(tgt, tot, "count") if tot else float("nan"))}


# --------------------------------------------------------------------------- 供给率
@dataclass
class SupplyBin:
    """一个（口径 × 频次档）的供给读数。"""
    scope: str
    freq_bin: str
    n: int = 0
    supplied: int = 0
    rate: float = float("nan")

    def to_dict(self) -> dict:
        return {"scope": self.scope, "freq_bin": self.freq_bin, "n": self.n,
                "supplied": self.supplied, "rate": self.rate}


def supply_report(table: NgramTable, eval_rows: Sequence[CorpusRow],
                  scope: str = "train") -> dict:
    """供给率：对一批位置，真人 token 在候选表里**能不能被供出来**。

    scope='train'          训练口径：查表**不排除**任何章节（表里含本行自己的证据）
    scope='generalization' 泛化口径：**章节级 LOO** —— 查表时排除「评测行自己所在章节」
                            的全部贡献 ⇒ 读数 = 不看本章自己这条证据时，别的章节会不会
                            写这个 token

    ★ 两种口径**分开报**（不同 scope ⇒ 不同 bundle key），**不许混用**。
    """
    if scope not in SCOPES:
        raise ValueError("scope 只能是 %s（两种口径必须分开命名、分开报）" % (SCOPES,))
    n = table.n
    bins = [SupplyBin(scope=scope, freq_bin=lab) for lab in FREQ_LABELS]
    tot = sup = 0
    hit_chapters: Set[str] = set()
    for row in eval_rows:
        toks = [int(t) for t in row.tokens]
        ch = row.chapter_id
        if ch in table.chapter_pairs:
            hit_chapters.add(ch)
        for i in range(n, len(toks)):
            ctx = tuple(toks[i - n:i])
            tgt = toks[i]
            if scope == "train":
                ok = table.count(ctx, tgt) > 0
            else:
                ok = (table.count(ctx, tgt) - table.chapter_count(ch, ctx, tgt)) > 0
            bi = freq_bin_index(table.token_freq[tgt])
            b = bins[bi]
            b.n += 1
            tot += 1
            if ok:
                b.supplied += 1
                sup += 1
    for b in bins:
        b.rate = (ir_eval.ratio_of(b.supplied, b.n, "count") if b.n else float("nan"))
    return {"scope": scope, "n": tot, "supplied": sup,
            "rate": (ir_eval.ratio_of(sup, tot, "count") if tot else float("nan")),
            "bins": bins, "n_by_bin": [b.n for b in bins],
            "rate_by_bin": [b.rate for b in bins],
            "loo": "none" if scope == "train" else "chapter_level",
            "loo_chapters_in_corpus": sorted(hit_chapters),
            "note": ("训练口径：表含全部章节（不排除本行自己的证据）"
                     if scope == "train" else
                     "泛化口径：章节级 LOO（排除评测行自己所在章节的全部贡献）")}


# --------------------------------------------------------------------------- 模型侧行内通路
@dataclass
class ModelNgramPath:
    """模型侧已有的**行内** n-gram 查表通路。

    语义与既有 ``atlas_forward.build_cands`` 同构（不 import 它：它在 20261019 侧且带模型依赖）：
      * 每行独立建表（行内 ⇒ 表里没有别的行的证据）
      * 上下文 = 前 ``ctx_len`` 个 token（默认 3 ⇒ 4-gram：3 token 上下文 → 下一 token）
      * kind ∈ {prompt, outline, prev, body}（对应模型前向的 pc_* 复制倾向通路）
      * K = 候选**输出**上限（build_cands 的 ``list(s)[:K]``）—— 只截断"模型能看到的候选列表"；
        **成员判定**（build_cands 的 ``hit[k][t] = y in s``）用的是**未截断**的后继集合

    ⇒ 因此这里同时存两样东西：``tables``（后继集合，成员判定口径）与
      ``counts``（后继次数，K 截断排序用）。K 截断的顺序在模型侧是 ``list(set)[:K]``（无序），
      这里改用 (次数降序, token 升序) 的**确定性**排序。
    """
    ctx_len: int = 3
    K: int = 32
    tables: Dict[str, Dict[Tuple[int, ...], Set[int]]] = field(default_factory=dict)
    counts: Dict[str, Dict[Tuple[int, ...], Dict[int, int]]] = field(default_factory=dict)

    # ---- 视图（把 ctx_len 元的通路当成 n 元的看 ⇒ 两边可比）----
    def suffix_counts(self, n: int) -> Dict[str, Dict[Tuple[int, ...], Dict[int, int]]]:
        """按上下文**后 n 个 token** 归并的后继次数表。

        ``counts`` 为空但 ``tables`` 有值时（外部手工构造的通路）⇒ 按次数 1 兜底。
        """
        src = self.counts
        if not src and self.tables:
            src = {k: {ctx: {nxt: 1 for nxt in succ} for ctx, succ in tab.items()}
                   for k, tab in self.tables.items()}
        out: Dict[str, Dict[Tuple[int, ...], Dict[int, int]]] = {}
        for kind, tab in src.items():
            v: Dict[Tuple[int, ...], Dict[int, int]] = defaultdict(dict)
            for ctx, d in tab.items():
                tgt = v[tuple(ctx[-n:])]
                for nxt, c in d.items():
                    tgt[nxt] = tgt.setdefault(nxt, 0) + c
            out[kind] = dict(v)
        return out

    def suffix_view(self, n: int) -> Dict[str, Dict[Tuple[int, ...], Set[int]]]:
        """按上下文**后 n 个 token** 归并（把 ctx_len 元的通路当成 n 元的看）⇒ 两边可比。"""
        return {kind: {ctx: set(d) for ctx, d in v.items()}
                for kind, v in self.suffix_counts(n).items()}

    def union_counts(self, n: int) -> Dict[Tuple[int, ...], Dict[int, int]]:
        u: Dict[Tuple[int, ...], Dict[int, int]] = defaultdict(dict)
        for _, v in self.suffix_counts(n).items():
            for ctx, d in v.items():
                tgt = u[ctx]
                for nxt, c in d.items():
                    tgt[nxt] = tgt.setdefault(nxt, 0) + c
        return dict(u)

    def union_view(self, n: int) -> Dict[Tuple[int, ...], Set[int]]:
        u: Dict[Tuple[int, ...], Set[int]] = defaultdict(set)
        for _, v in self.suffix_view(n).items():
            for ctx, s in v.items():
                u[ctx].update(s)
        return dict(u)


def _topk_set(counts: Dict[int, int], K: int) -> Set[int]:
    """按 (次数降序, token 升序) 取前 K 个后继 —— 确定性排序（模型侧是 list(set)[:K]，无序）。"""
    if K <= 0 or len(counts) <= K:
        return set(counts)
    items = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:K]
    return {k for k, _ in items}


def model_path_from_rows(rows: Sequence[CorpusRow], ctx_len: int = 3, K: int = 32,
                          kinds: Sequence[str] = ("body",)) -> ModelNgramPath:
    """按**行内**口径重建模型侧 n-gram 通路（与 build_cands 同构；纯 CPU）。

    段口径（同 build_cands 的 ``kinds``）：
      * ``prompt``  = **全部段**（build_cands 里 ``secs = 所有 SECTION``）
      * ``outline`` = 本章大纲 段
      * ``prev``    = 上一章结尾 段
      * ``body``    = 除 outline/prev 外的段（模型生成侧正文）

    ⚠️ 与 build_cands 的**已知差异**（零 GPU 前提下的诚实近似，见 match_model_path 的 note）：
      模型侧是「prompt 侧建 body 表、response 侧建 prompt/outline/prev 表」的**跨侧**查表；
      这里按单行 token 流、行内同 kind 段重建（拿不到真实 prompt/response 切分）。
    """
    path = ModelNgramPath(ctx_len=int(ctx_len), K=int(K))
    for row in rows:
        toks = [int(t) for t in row.tokens]
        if len(toks) < ctx_len:
            continue
        segs = list(row.seg_ids) if row.seg_ids else [0] * len(toks)
        names = list(row.seg_names) if row.seg_names else ["body"] * len(toks)
        all_segs = set(range(len(names)))
        kind_segs: Dict[str, Set[int]] = {}
        special: Set[int] = set()          # outline/prev 段：从 body 里扣掉
        # 先认领具名段（outline/prev），剩下的才算 body（与 build_cands 同构）
        for k in [x for x in kinds if x not in ("body", "prompt")]:
            cn = {"outline": ("本章大纲",), "prev": ("上一章结尾",)}.get(k, ())
            s = {i for i, nm in enumerate(names)
                 if nm.lower() == k or k in nm.lower() or nm in cn}
            kind_segs[k] = s
            special |= s
        for k in [x for x in kinds if x == "body"]:
            kind_segs[k] = all_segs - special
        for k in [x for x in kinds if x == "prompt"]:
            kind_segs[k] = set(all_segs)   # build_cands: prompt 表 = 全部段
        for k in kinds:
            ok = kind_segs.get(k) or set()
            if not ok:
                continue
            rowtab: Dict[Tuple[int, ...], Dict[int, int]] = defaultdict(dict)
            for i in range(ctx_len, len(toks)):
                # 窗口（上下文 + 后继）必须整段落在同一个 kind 里
                if any(segs[j] not in ok for j in range(i - ctx_len, i + 1)):
                    continue
                ctx = tuple(toks[i - ctx_len:i])
                d = rowtab[ctx]
                d[toks[i]] = d.setdefault(toks[i], 0) + 1
            tab = path.tables.setdefault(k, {})
            cnt = path.counts.setdefault(k, {})
            for ctx, d in rowtab.items():
                tab.setdefault(ctx, set()).update(d)
                cd = cnt.setdefault(ctx, {})
                for nxt, c in d.items():
                    cd[nxt] = cd.setdefault(nxt, 0) + c
    return path


def match_model_path(corpus_table: NgramTable, model_path: ModelNgramPath,
                     n: Optional[int] = None) -> dict:
    """语料候选表 × 模型侧行内 n-gram 通路 ⇒ 覆盖率。

    "表在模型内以什么形式存在"的度量：模型那条行内查表通路能覆盖多少语料候选。
    上下文长度不同（模型 ctx_len=3 vs 语料 n=2）⇒ 用**后缀视图**对齐
    （把模型通路当成 n 元的看），并在口径 extra 里记下对齐方式。

    两个读数（**分开报，不混用**）：
      * ``rate``      成员判定口径：模型命中判定用**未截断**的后继集合（同 build_cands 的 ``y in s``）
      * ``rate_topk`` 候选可见口径：模型每上下文只能看 **K** 个候选（截断后还剩多少）
    """
    n = int(n or corpus_table.n)
    views = model_path.suffix_view(n)          # {kind: {ctx: 后继集合}}
    cnts = model_path.suffix_counts(n)         # {kind: {ctx: {nxt: 次数}}}
    union = model_path.union_view(n)           # {ctx: 后继集合}
    union_c = model_path.union_counts(n)       # {ctx: {nxt: 次数}}

    def _cover(sets: Dict[Tuple[int, ...], Set[int]],
               counts: Optional[Dict[Tuple[int, ...], Dict[int, int]]] = None,
               topk: bool = False) -> Tuple[int, int]:
        n_cand = n_cov = 0
        for ctx, d in corpus_table.pairs.items():
            if topk:
                s = _topk_set((counts or {}).get(ctx, {}), model_path.K)
            else:
                s = sets.get(ctx) or set()
            for nxt in d:
                n_cand += 1
                if nxt in s:
                    n_cov += 1
        return n_cand, n_cov

    n_cand, n_cov = _cover(union)
    _, n_cov_k = _cover(union, union_c, topk=True)
    per_kind = {}
    for kind, v in sorted(views.items()):
        c, cv = _cover(v)
        _, cvk = _cover(v, cnts.get(kind, {}), topk=True)
        per_kind[kind] = {"n_candidates": c, "n_covered": cv,
                          "rate": (ir_eval.ratio_of(cv, c, "count") if c else float("nan")),
                          "n_covered_topk": cvk,
                          "rate_topk": (ir_eval.ratio_of(cvk, c, "count")
                                        if c else float("nan")),
                          "n_keys": len(v)}
    return {"rate": (ir_eval.ratio_of(n_cov, n_cand, "count") if n_cand else float("nan")),
            "rate_topk": (ir_eval.ratio_of(n_cov_k, n_cand, "count")
                          if n_cand else float("nan")),
            "n_candidates": n_cand, "n_covered": n_cov, "n_covered_topk": n_cov_k,
            "per_kind": per_kind,
            "model_ctx_len": model_path.ctx_len, "K": model_path.K, "corpus_n": corpus_table.n,
            "ctx_align": "suffix_view" if model_path.ctx_len != n else "exact",
            "note": ("rate = 成员判定口径（模型命中判定用未截断的后继集合，同 build_cands 的 y in s）；"
                     "rate_topk = 候选可见口径（每上下文只看 K=%d 个候选，按次数降序确定性截断）。"
                     "⚠️ 行内重建是 build_cands 的近似：模型侧是『prompt 侧建 body 表、response 侧建 "
                     "prompt/outline/prev 表』的跨侧查表，这里按行内同 kind 段建表"
                     % model_path.K)}


# --------------------------------------------------------------------------- 合成语料
def synthetic_corpus(n_rows: int = 48, n_chapters: int = 8, vocab: int = 8,
                     length: int = 48, seed: int = 0) -> List[CorpusRow]:
    """合成小语料（自检用，零 I/O、零 GPU）。

    刻意造出六种频次档 + 章节私有结构：
      * 章节签名 token（只在本章出现）⇒ 章节级 LOO 一定把它扣掉
      * 稀有度阶梯（freq 1 / 2-3 / 4-10 / 11-100）
      * 中频随机 token（freq 101-1k）
      * 重复行 token（freq >1k）
    """
    rng = random.Random(seed)
    rows: List[CorpusRow] = []
    per_ch = max(1, n_rows // n_chapters)
    n_struct = max(1, per_ch // 2)          # 每章一半"结构行"、一半"重复行"
    struct_j = 0
    for i in range(n_rows):
        ch = i % n_chapters
        rnd = i // n_chapters               # 该章内第几轮
        if rnd < n_struct:
            # 稀有度阶梯：1 / 2-3 / 4-10 / 11-100 各有货
            if struct_j < 3:
                rare = 3000
            elif struct_j < 10:
                rare = 3001
            elif struct_j < 22:
                rare = 3002
            else:
                rare = 3003
            toks = [900 + ch]                        # 章节签名（freq = 章内行数）
            toks.append(rng.randrange(vocab))         # 中频 token
            toks.append(rare)                         # 稀有度阶梯 token（放在可被评测到的位置）
            while len(toks) < length - 1:
                toks.append(rng.randrange(vocab))     # 中频 token
            toks.append(5000 + i)                     # 唯一 token（freq = 1）
            struct_j += 1
        else:
            toks = [6000] * (length - 1) + [6000]         # 重复行（freq > 1k）
        rows.append(CorpusRow(tokens=toks, chapter_id="ch%02d" % ch, sample_id="r%03d" % i))
    return rows


# --------------------------------------------------------------------------- 真实语料（可选）
def load_final3_rows(path: Optional[str] = None, encode: Optional[Callable[[str], List[int]]] = None,
                     max_rows: Optional[int] = None, field_name: str = "chosen",
                     chapter_prefix: str = "FINAL3") -> List[CorpusRow]:
    """从真实语料池（FINAL3 jsonl）读行。

    ⚠️ 真实池很重（10,104 章）⇒ **自检绝不调用本函数**；这里只是把路径写成一个可选参数。
    ``encode`` 必须显式提供（tokenize 函数）：没有它就不做 token 化，直接报错（不猜）。
    """
    if encode is None:
        raise ValueError("load_final3_rows 需要显式提供 encode（str -> List[int] 的 tokenize 函数）；"
                         "真实池太重，不设默认")
    if path is None:
        path = str(paths.final3_pool())
    rows: List[CorpusRow] = []
    with open(path, encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if max_rows is not None and i >= max_rows:
                break
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            toks = list(encode(r.get(field_name) or ""))
            if not toks:
                continue
            rows.append(CorpusRow(tokens=toks, chapter_id="%s:%d" % (chapter_prefix, i),
                                   sample_id=str(r.get("id") or "r%06d" % i)))
    return rows


# --------------------------------------------------------------------------- builder
class CorpusBundleBuilder:
    """语料消费层入口：rows + n + 口径 ⇒ List[Bundle]（与模型侧同构）。"""

    def __init__(self, n: int = 2, scopes: Sequence[str] = SCOPES,
                 script: str = "atlas_runtime.corpus", snapshot_id: str = "",
                 model_path: Optional[ModelNgramPath] = None,
                 eval_rows: Optional[Sequence[CorpusRow]] = None):
        self.n = int(n)
        self.scopes = tuple(scopes)
        self.script = script
        self.snapshot_id = snapshot_id
        self.model_path = model_path
        self.eval_rows = eval_rows
        self.table: Optional[NgramTable] = None

    def build(self, rows: Sequence[CorpusRow],
              eval_rows: Optional[Sequence[CorpusRow]] = None) -> List[Bundle]:
        import numpy as np
        rows = list(rows)
        ev = list(eval_rows) if eval_rows is not None else (
            list(self.eval_rows) if self.eval_rows is not None else rows)
        # 章级副本只跟踪**评测章**（LOO 只扣它们的贡献）⇒ 真实语料时省一份全表
        table = NgramTable(rows, n=self.n, track_chapters={r.chapter_id for r in ev})
        self.table = table
        n_ch = len({r.chapter_id for r in rows})
        rowset = "corpus:%d rows/%d chapters" % (len(rows), n_ch)
        prov = Provenance(artifact="", script=self.script, model_hash="", snapshot_id=self.snapshot_id)
        out: List[Bundle] = []

        # ---- 1) 表结构（scope=n/a：它们描述语料本身，不属于训练/泛化测量）----
        cal_tab = Caliber(estimator="atlas_runtime.corpus.ngram", rowset=rowset, n=len(rows),
                          aggregation="count_unique", scope="n/a",
                          extra={"n_gram": self.n, "chapters": n_ch,
                                 "dedup": "by (ctx,nxt) pair；不按上下文去重（保留创作多样性）"})
        out.append(Bundle(key="corpus.ngram.keys", value=int(table.keys_count), kind="scalar",
                          caliber=cal_tab, provenance=prov, unit="count",
                          meta={"note": "唯一上下文（n 元组）数"}))
        out.append(Bundle(key="corpus.ngram.pairs", value=int(table.pairs_count), kind="scalar",
                          caliber=cal_tab, provenance=prov, unit="count",
                          meta={"note": "去重后的 (ctx,nxt) 对数（≥ 键数 ⇒ 同上下文的多个后继被保留）"}))

        # ---- 2) 覆盖率（表结构量：scope=n/a，但**表是全量表** ⇒ 训练口径的证据）----
        cov = table.coverage([r.tokens for r in ev])
        cal_cov = Caliber(estimator="atlas_runtime.corpus.ngram.coverage", rowset=rowset,
                          n=int(cov["n"]), aggregation="mean_over_positions", scope="n/a",
                          extra={"n_gram": self.n, "target_rate": float(cov["target_rate"]),
                                 "table": "full（全量表：训练口径的证据，含评测行自己那条）",
                                 "note": "位置覆盖率 = 能在表里找到后继的位置比例；"
                                         "表为全量表（训练口径）；留出口径的读数见 "
                                         "corpus.supply@generalization（章节级 LOO）"})
        out.append(Bundle(key="corpus.ngram.coverage", value=float(cov["rate"]), kind="scalar",
                          caliber=cal_cov, provenance=prov, unit="probability",
                          meta={"hit": int(cov["hit"]), "target_rate": float(cov["target_rate"]),
                                "note": "位置覆盖率（更严的 target_rate 在 caliber.extra）"}))

        # ---- 3) 供给率（两种口径：分开命名、分开报、分开存）----
        for scope in self.scopes:
            rep = supply_report(table, ev, scope=scope)
            cal = Caliber(estimator="atlas_runtime.corpus.supply", rowset=rowset, n=int(rep["n"]),
                          aggregation="mean_over_positions", scope=scope,
                          extra={"n_gram": self.n, "loo": rep["loo"],
                                 "freq_bins": list(FREQ_LABELS), "n_by_bin": rep["n_by_bin"],
                                 "rate_by_bin": rep["rate_by_bin"], "note": rep["note"]})
            out.append(Bundle(key=supply_key(scope), value=float(rep["rate"]),
                              kind="scalar", caliber=cal, provenance=prov, unit="probability",
                              meta={"scope": scope, "supplied": int(rep["supplied"]),
                                    "loo": rep["loo"], "note": rep["note"]}))
            out.append(Bundle(key=supply_key(scope, by_freq=True),
                              value=np.asarray([b.rate for b in rep["bins"]], dtype=np.float64),
                              kind="vector", axes={"freq_bin": Axis("freq_bin", list(FREQ_LABELS))},
                              caliber=cal, provenance=prov, unit="probability",
                              meta={"primary_axis": "freq_bin",
                                    "n_by_bin": rep["n_by_bin"],
                                    "supplied_by_bin": [b.supplied for b in rep["bins"]],
                                    "scope": scope}))

        # ---- 4) 模型行内通路对齐（语料候选表 × 模型内部 n-gram 通路）----
        mp = self.model_path if self.model_path is not None else model_path_from_rows(rows)
        mm = match_model_path(table, mp)
        cal_m = Caliber(estimator="atlas_runtime.corpus.match", rowset=rowset,
                        n=int(mm["n_candidates"]), aggregation="share_over_candidate_pairs",
                        scope="n/a",
                        extra={"model_ctx_len": mm["model_ctx_len"], "K": mm["K"],
                               "corpus_n": mm["corpus_n"], "ctx_align": mm["ctx_align"],
                               "rate_full": float(mm["rate"]), "rate_topk": float(mm["rate_topk"]),
                               "per_kind": mm["per_kind"], "note": mm["note"]})
        out.append(Bundle(key="corpus.match_internal", value=float(mm["rate"]), kind="scalar",
                          caliber=cal_m, provenance=prov, unit="probability",
                          meta={"n_candidates": int(mm["n_candidates"]),
                                "n_covered": int(mm["n_covered"]),
                                "n_covered_topk": int(mm["n_covered_topk"]),
                                "rate_topk": float(mm["rate_topk"]),
                                "per_kind": mm["per_kind"],
                                "note": "value = 成员判定口径；rate_topk = 候选可见口径（K 截断）"}))
        return out


# --------------------------------------------------------------------------- 判据（纯函数）
def _c_ngram_coverage(ctx: EvalCtx) -> dict:
    b = ctx.bundle("corpus.ngram.coverage")
    v = float(b.value)
    return {"verdict": "语料 n-gram 表覆盖率 %.4f" % v, "value": v,
            "detail": "位置覆盖率 = 能在表里找到后继的位置比例（n=%d；表为全量表＝训练口径的证据）"
                      % b.caliber.n,
            "caliber": b.caliber}


def _c_supply(scope: str):
    label = "训练口径" if scope == "train" else "泛化口径（章节级 LOO）"

    def fn(ctx: EvalCtx) -> dict:
        b = ctx.bundle(supply_key(scope))
        v = float(b.value)
        return {"verdict": "%s供给率 %.4f" % (label, v), "value": v,
                "detail": "%s（n=%d，频次档 %s）" % (b.meta.get("note", ""), b.caliber.n,
                                                  "/".join(FREQ_LABELS)),
                "caliber": b.caliber}
    return fn


def _c_supply_by_freq(scope: str):
    import numpy as np
    label = "训练口径" if scope == "train" else "泛化口径（章节级 LOO）"

    def fn(ctx: EvalCtx) -> dict:
        b = ctx.bundle(supply_key(scope, by_freq=True))
        arr = np.asarray(b.value, dtype=np.float64)
        parts = ["%s %.3f" % (lab, v) for lab, v in zip(FREQ_LABELS, arr)]
        return {"verdict": "%s分频次供给率：%s" % (label, " ｜ ".join(parts)),
                # ★ 只放一条可比的序列（rate）；各档 n 走 detail / caliber.extra，
                #   不混进同一根 y 轴（rate∈[0,1] 与 n（几百上千）不同量纲）
                "value": {"labels": list(FREQ_LABELS), "供给率": [float(v) for v in arr]},
                "detail": "频次档 = 真人 token 在语料里的单字频次；n 各档位置数 %s"
                          % (b.meta.get("n_by_bin"),),
                "caliber": b.caliber,
                "plots": [{"type": "bar",
                           "x": {"name": "freq_bin", "labels": list(FREQ_LABELS)},
                           "y": {"name": "供给率", "unit": "probability"},
                           "series": [{"name": "供给率"}]}]}
    return fn


def _c_match_internal(ctx: EvalCtx) -> dict:
    b = ctx.bundle("corpus.match_internal")
    v = float(b.value)
    vk = float(b.caliber.extra.get("rate_topk", float("nan")))
    return {"verdict": "模型行内 n-gram 通路覆盖 %.2f%% 语料候选（候选可见口径 %.2f%%）"
                       % (v * 100, vk * 100), "value": v,
            "detail": "模型 ctx_len=%s vs 语料 n=%s（%s）；K=%s；"
                      "成员判定口径（未截断后继集）= %.4f，候选可见口径（K 截断）= %.4f"
                      % (b.caliber.extra.get("model_ctx_len"), b.caliber.extra.get("corpus_n"),
                         b.caliber.extra.get("ctx_align"), b.caliber.extra.get("K"), v, vk),
            "caliber": b.caliber}


CORPUS_CRITERIA: List[Criterion] = [
    Criterion(key="corpus.ngram.coverage",
              proposition="语料 n-gram 候选表对一批 token 序列的覆盖率",
              fn=_c_ngram_coverage, inputs=["corpus.ngram.coverage"], unit="probability",
              note="读数型：表本身的覆盖能力"),
    Criterion(key="corpus.supply.train",
              proposition="训练口径下真人 token 在语料 n-gram 候选表里的供给率",
              fn=_c_supply("train"), inputs=[supply_key("train")], unit="probability",
              requires={"scope": "train"},
              note="训练口径：表含全部章节（不排除本行自己的证据）"),
    Criterion(key="corpus.supply.generalization",
              proposition="泛化口径（章节级 LOO）下语料 n-gram 候选表还能供给多少真人 token",
              fn=_c_supply("generalization"), inputs=[supply_key("generalization")],
              unit="probability", requires={"scope": "generalization"},
              note="泛化口径：章节级 LOO（排除评测行自己所在章节的全部贡献）"),
    Criterion(key="corpus.supply_by_freq.train",
              proposition="训练口径下真人 token 在语料候选表里的供给率随频次怎么变",
              fn=_c_supply_by_freq("train"), inputs=[supply_key("train", by_freq=True)],
              unit="probability", requires={"scope": "train"},
              note="分频次档（1 / 2-3 / 4-10 / 11-100 / 101-1k / >1k）"),
    Criterion(key="corpus.supply_by_freq.generalization",
              proposition="泛化口径下真人 token 在语料候选表里的供给率随频次怎么变",
              fn=_c_supply_by_freq("generalization"), inputs=[supply_key("generalization", by_freq=True)],
              unit="probability", requires={"scope": "generalization"},
              note="分频次档（章节级 LOO）"),
    Criterion(key="corpus.match_internal",
              proposition="模型行内 n-gram 查表通路能覆盖多少语料候选",
              fn=_c_match_internal, inputs=["corpus.match_internal"], unit="probability",
              note="用于度量『表在模型内以什么形式存在』"),
]
