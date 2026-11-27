"""atlas_runtime.probes.lexicon -- **词表自述**（模型怎么把字压成 token）

词表这一面，模型自己知道两件事，都是**计数**（L1 硬件/语料计数，不是算出来的）：
  * `lexicon.vocab_size`   词表有多大
  * `lexicon.n_chars`      被评测真实行里一共多少个字
  * `lexicon.n_tokens`     同一批行被切成多少个 token
  * `lexicon.special_tokens` 特殊 token 个数

**压缩比（chars_per_token）不再在这里算**：设计 §3.2 PY-1 —— 两个已有计数的比值
是 L2，必须写成 IR 公式由 Rust 求值（`atlas.ratio`，见 `ir/lexicon_ratio.json`）。
本探针只把两端计数交出去，并登记这条 IR 计算。

**口径**：计数按**被评测的真实行**算 ⇒ 与这个模型、这批语料绑定；
跑批侧把字符数与 token 数放进 `batch.extra['lexicon']`，本探针只负责成量（不自己造数）。
没有 extra ⇒ 不出数。
"""
from __future__ import annotations

from typing import List

from .base import Probe, ProbeContext


class LexiconProbe(Probe):
    """词表大小 + 字符数 + token 数（比值交给 IR）。"""

    key = "lexicon"
    needs_roles = ()
    unit = "count"

    def collect(self, ctx: ProbeContext) -> List:
        extra = ctx.batch.extra or {}
        lex = extra.get("lexicon")
        if not lex:
            return []                    # 跑批侧没给 ⇒ 不出数

        out = []
        vocab = lex.get("vocab")
        if vocab:
            out.append(self.make(ctx, "vocab_size", float(vocab), unit="count",
                                 meta={"meaning": "词表大小",
                                       "ir_level": "l1",
                                       "plain": "它的词表有 %s 个 token" % _fmt(int(vocab))}))
        chars = lex.get("chars")
        toks = lex.get("tokens")
        if chars is not None and toks is not None:
            out.append(self.make(ctx, "n_chars", float(chars), unit="count",
                                 meta={"meaning": "被评测真实行的字符数（计数，不是算出来的）",
                                       "ir_level": "l1",
                                       "ir_formulas": {"chars_per_token": "atlas.ratio"},
                                       "caliber_inputs": {"n_chars": float(chars),
                                                          "n_tokens": float(toks)}}))
            out.append(self.make(ctx, "n_tokens", float(toks), unit="count",
                                 meta={"meaning": "同一批行被切成的 token 数",
                                       "ir_level": "l1",
                                       "ir_formulas": {"chars_per_token": "atlas.ratio"}}))
        n_special = lex.get("special")
        if n_special is not None:
            out.append(self.make(ctx, "special_tokens", float(n_special), unit="count",
                                 meta={"meaning": "特殊 token（对话模板/填充等）个数",
                                       "ir_level": "l1",
                                       "plain": "它有 %s 个特殊 token 留给对话模板"
                                                % _fmt(int(n_special))}))
        return out


def _fmt(n: int) -> str:
    """展示用：原样报数。

    不做「几万」这类换算 —— 除法是 L2（PY-1），显示层的口径不该让运行时产生算术。
    """
    return str(int(n))
