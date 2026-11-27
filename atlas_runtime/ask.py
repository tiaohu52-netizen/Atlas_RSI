"""atlas_runtime.ask -- **问答层**：自然语言 → 判据 → 带口径的答案

纪律（写进代码，不靠人记）：
  1. **不编答案**：匹配不到判据 ⇒ 明确返回"没有匹配到判据"并列出**可问的命题清单**
     （``candidates`` 机器可读 / ``askable`` 人读；宁可说不知道，也不猜一个数出来）
  2. **答案必须带口径**：scope 与 n 必出现（数字离开口径就没有意义）
  3. **只路由、不算数**：算术留在 L3 判据层（judge），问答层只负责"问对判据"
  4. **口径不许默认隐身**：问题没写口径（训练 / 泛化 LOO）⇒ 答案里补一句"按哪个口径答的"

路由方式：关键词 / 同义词匹配判据的 ``criterion`` key 与 ``proposition``
（如 问"命中" → readout.hit；问"虚胖 / 系统占多少" → attn.bloat）。
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Tuple

from .contract import Criterion, Judgment, Snapshot
from .criteria import builtins
from .criteria.core import judge
from .corpus import CORPUS_CRITERIA

# 关键词 / 同义词表（同义词是主路由；命题文本是兜底）
SYNONYMS: Dict[str, Tuple[str, ...]] = {
    "readout.hit": ("命中", "命中率", "猜对", "对不对", "准确率", "正确率", "top1", "top-1",
                    "预测准", "对的"),
    "readout.nll": ("nll", "困惑", "困惑度", "对数似然", "负对数", "损失", "nats", "熵",
                    "不确定性", "似然"),
    "attn.budget": ("预算", "注意力预算", "注意力分配", "注意力占比", "各段", "注意力量",
                    "attention", "注意力的分布"),
    "attn.bloat": ("虚胖", "bloat", "系统占", "占多少", "白占", "浪费", "无效注意力",
                   "占注意力", "占掉"),
    "abl.state_loss": ("状态分布", "状态损失", "分布损失", "自轨迹", "自己写的", "换成自己",
                       "state_loss", "上下文是模型"),
    "corpus.ngram.coverage": ("覆盖率", "覆盖", "ngram表覆盖", "候选表覆盖", "表覆盖",
                              "能覆盖多少位置"),
    "corpus.supply.train": ("训练口径", "供给率", "供给", "语料供给", "ngram供给", "表供给",
                            "训练"),
    "corpus.supply.generalization": ("泛化口径", "供给率", "供给", "loo", "留一", "留出",
                                      "章节级loo", "泛化"),
    "corpus.supply_by_freq.train": ("分频次", "频次档", "按频次", "随频次", "频次", "分档"),
    "corpus.supply_by_freq.generalization": ("分频次", "频次档", "按频次", "随频次", "频次",
                                             "分档"),
    "corpus.match_internal": ("行内", "模型内", "match_internal", "内部通路", "模型通路",
                              "表在模型内", "以什么形式存在"),
}

_CJK = re.compile(r"[一-鿿]+")
_NO_MATCH = "没有匹配到判据"

# 口径词：问题里没写口径时，答案必须说明"这是按哪个口径答的"（不许让口径默认隐身）
SCOPE_WORDS = {
    "train": ("训练", "train"),
    "generalization": ("泛化", "loo", "留一", "留出", "generalization"),
}
SCOPE_LABEL = {"train": "训练口径", "generalization": "泛化口径（章节级 LOO）"}


def default_criteria() -> List[Criterion]:
    """默认可问判据 = 内置判据（含语料侧）。

    **按 key 去重**：builtins.all_criteria() 已经把语料判据注册进去了，
    再拼一遍 CORPUS_CRITERIA 会让每条语料判据出现两次（判决列表会重复）。
    """
    out = {}
    for c in list(builtins.all_criteria()) + list(CORPUS_CRITERIA):
        out[c.key] = c
    return list(out.values())


def _norm(s: str) -> str:
    return re.sub(r"\s+", "", str(s or "")).lower()


def _cjk(s: str) -> str:
    return "".join(_CJK.findall(str(s or "")))


def _lcs_len(a: str, b: str) -> int:
    """最长公共子串长度（问题与命题的中文部分）。"""
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    best = 0
    for i in range(1, len(a) + 1):
        cur = [0] * (len(b) + 1)
        ai = a[i - 1]
        for j in range(1, len(b) + 1):
            if ai == b[j - 1]:
                cur[j] = prev[j - 1] + 1
                if cur[j] > best:
                    best = cur[j]
        prev = cur
    return best


def _keywords(c: Criterion) -> List[str]:
    """判据的同义词集合（主路由）。"""
    return [k.lower() for k in SYNONYMS.get(c.key, ())]


def _key_tokens(c: Criterion) -> List[str]:
    """判据 key 里的英文词元（次路由，权重低于同义词）。"""
    return [p.lower() for p in re.split(r"[.\-_/\s]+", c.key) if len(p) >= 3]


def route(question: str, criteria: Sequence[Criterion]) -> Tuple[Optional[Criterion], List[Criterion]]:
    """把自然语言问题路由到判据。返回 (最佳命中, 其它候选)。

    匹配优先级：key 直呼 > 同义词 > key 英文词元 > 命题文本的公共子串（兜底）。
    同层内按命中条数、再按命中词长度排序；完全并列时保持目录顺序（稳定排序）。
    """
    q = _norm(question)
    qc = _cjk(question)
    scored: List[Tuple[int, int, int, Criterion]] = []
    for c in criteria:
        k = _norm(c.key)
        if k and k in q:
            scored.append((3, 1, len(k), c))
            continue
        syn = [kw for kw in _keywords(c) if kw and kw in q]
        if syn:
            scored.append((2, len(syn), max(len(x) for x in syn), c))
            continue
        kt = [t for t in _key_tokens(c) if t and t in q]
        if kt:
            scored.append((1, len(kt), max(len(x) for x in kt), c))
            continue
        n = _lcs_len(qc, _cjk(c.proposition))     # 兜底：与命题中文部分的长公共子串
        if n >= 4:
            scored.append((0, n, n, c))
    if not scored:
        return None, []
    scored.sort(key=lambda t: (-t[0], -t[1], -t[2]))
    best = scored[0][3]
    others = [t[3] for t in scored[1:]]
    return best, others


def _scope_of_criterion(c: Criterion) -> Optional[str]:
    """判据要求的口径（从 key 尾部推：….train / ….generalization）。"""
    for sc in ("generalization", "train"):
        if c.key.endswith("." + sc):
            return sc
    return None


def _caliber_note(question: str, crit: Criterion) -> str:
    """问题没写口径时补一句"按哪个口径答的"（口径不许默认隐身）。"""
    sc = _scope_of_criterion(crit)
    if sc is None:
        return ""
    q = _norm(question)
    if any(w in q for w in SCOPE_WORDS[sc]):
        return ""
    other = "generalization" if sc == "train" else "train"
    return "（问题未指定口径 ⇒ 此处按%s答；要%s请在问题里写明）" % (SCOPE_LABEL[sc], SCOPE_LABEL[other])


def _answer_of(j: Judgment, snapshot: Optional[Snapshot] = None) -> str:
    """判决 → 人话答案（**必须带 scope 与 n**）。

    被拒的判决没有 caliber ⇒ 从**引发拒绝的 bundle**里取口径（没有 bundle 才写 ?），
    这样"拒绝出数"也能说清是在什么口径下拒的。
    """
    cal = dict(j.caliber or {})
    if not cal and snapshot is not None:
        for k in j.inputs:
            if snapshot.has(k):
                cal = snapshot.get(k).caliber.to_dict()
                break
    scope = cal.get("scope", "?")
    n = cal["n"]
    if j.status == "ok":
        return "%s（scope=%s ｜ n=%s ｜ 估计器=%s ｜ 行集=%s）" % (
            j.verdict or j.proposition, scope, n, cal.get("estimator", "?"), cal.get("rowset", "?"))
    if j.status == "rejected":
        return "判据 %s 拒绝出数：%s（scope=%s ｜ n=%s）" % (j.criterion, j.reason, scope, n)
    return "判据 %s 求值出错：%s（scope=%s ｜ n=%s）" % (j.criterion, j.reason, scope, n)


def ask(snapshot: Snapshot, question: str, criteria: Optional[Sequence[Criterion]] = None,
        extra: Optional[dict] = None) -> dict:
    """问一句，返回答案 + 判决 + 口径。

    匹配不到判据 ⇒ ``matched=False``、答案明说"没有匹配到判据"，并列出**可问的命题清单**
    （``candidates`` 机器可读 / ``askable`` 人读；**不编答案**）。
    """
    catalog = list(criteria) if criteria is not None else default_criteria()
    askable = [{"criterion": c.key, "proposition": c.proposition,
                "requires": dict(c.requires or {})} for c in catalog]
    askable_text = "\n".join("  - %s：%s" % (c["criterion"], c["proposition"]) for c in askable)
    crit, others = route(question, catalog)
    if crit is None:
        return {"question": question, "matched": False, "answer": _NO_MATCH,
                "criterion": None, "value": None, "status": None,
                "judgment": None, "caliber": None, "scope": None, "n": None,
                "candidates": askable, "askable": askable_text, "alternatives": []}
    j = judge(snapshot, crit, extra)
    cal = dict(j.caliber or {})
    answer = _answer_of(j, snapshot) + _caliber_note(question, crit)
    return {"question": question, "matched": True, "answer": answer,
            "criterion": crit.key, "value": j.value, "status": j.status,
            "judgment": j.to_dict(), "caliber": cal,
            "scope": cal.get("scope"), "n": cal.get("n"),
            "candidates": askable, "askable": askable_text,
            "alternatives": [{"criterion": c.key, "proposition": c.proposition} for c in others]}
