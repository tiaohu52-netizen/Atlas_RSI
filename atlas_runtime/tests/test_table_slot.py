#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""atlas_runtime 自检之「表槽真的影响模型」：n-gram 表作为扩展位置的两个生效通道

对照的契约（此前 NGramTableSlot 只声明、不生效 ⇒ 那是缺口）：
  T1 通道①（推理期 decode_bias）：挂上表槽后模型输出**确实变了**（表真的改了分布）
  T2 可开关：detach() 后输出**逐位**回到挂载前
  T3 通道②（训练期 target_aux）：aux_term 标量 / 有限 / 可微，backward() 不报错
  T4 可计量：槽的 bundle（slot.table.<slot_key>）通过 Bundle.validate()（口径齐全）
  T5 通道可单独关：channel='decode_bias' / 'target_aux' 各自独立
  T6 角色化：输出头改了名照样挂得上（不写死架构专属路径）
  T7 统一入口：corpus.NgramTable 形态 + 走 SlotRegistry 装载（与 LoRA 槽同一条通路）

零 GPU、CPU、秒级。
"""
import os
import sys

import numpy as np
import torch

PKG_PARENT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PKG_PARENT)

from atlas_runtime.contract import Bundle                                  # noqa: E402
from atlas_runtime.corpus import CorpusRow, NgramTable                     # noqa: E402
from atlas_runtime.declaration import declare                              # noqa: E402
from atlas_runtime.slots import SlotRegistry                               # noqa: E402
from atlas_runtime.slots_table import TableSlot, TableSlotSpec             # noqa: E402
from atlas_runtime.synth import ToyCausalLM, ToyConfig, dense_toy           # noqa: E402

FAILED = []


class _Logits:
    """与 synth._Out 同形（自带 logits 属性即可）。"""

    def __init__(self, logits):
        self.logits = logits
        self.hidden_states = None


class RenamedHeadToy(ToyCausalLM):
    """同一套骨架，但**输出头改了名**（output_projection）—— 槽不该写死模块名。"""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.output_projection = self.lm_head
        del self.lm_head

    def forward(self, input_ids=None, **kw):
        x = self.model.embed_tokens(input_ids)
        for l in self.model.layers:
            x = l(x)
        x = self.model.norm(x)
        return _Logits(self.output_projection(x))


def renamed_toy(seed=0, **kw):
    torch.manual_seed(seed)
    return RenamedHeadToy(ToyConfig(num_experts=0, **kw))


def chk(name, cond, detail=""):
    print(("  PASS  " if cond else "  FAIL  ") + name + ("" if cond else "   << " + str(detail)[:220]))
    if not cond:
        FAILED.append(name)


# --------------------------------------------------------------------------- 造料
def make_case(T=48, n=2, seed=0, small=8):
    """一条小词表的 token 序列 + 由它建出来的 n-gram 表（保证表有命中位置）。"""
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, small, (1, T), generator=g)
    tgt = torch.roll(ids, -1, dims=1)          # teacher forcing：target[t] = 下一个 token
    tgt[0, -1] = -100                          # 末位无效
    table = {}
    row = ids[0].tolist()
    for i in range(n, len(row)):
        table.setdefault(tuple(row[i - n:i]), []).append(row[i])
    return ids, tgt, table


def make_spec(channel="both", weight=8.0, n=2, topk=32, key="ngram.synth"):
    return TableSlotSpec(key=key, kind="table", attach={"role": "lm_head"},
                         effect="forward", applies_at="both",
                         visible=["slot.table.%s" % key],
                         metric={"estimator": "atlas_runtime.slots_table"},
                         channel=channel, weight=weight, n_gram=n, topk=topk)


def hit_positions(ids, table, n):
    """测试侧独立复算的命中位置（不复用被测代码的私有方法）。"""
    row = ids[0].tolist()
    out = []
    for t in range(n - 1, len(row)):
        succ = table.get(tuple(row[t - n + 1:t + 1]))
        if succ:
            out.append((t, list(succ)))
    return out


def bitwise_equal(a, b):
    """逐位比较（-0.0 与 0.0 也要分得出来）。"""
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    ia = a.detach().contiguous().view(torch.int32)
    ib = b.detach().contiguous().view(torch.int32)
    return bool(torch.equal(ia, ib))


# --------------------------------------------------------------------------- 断言
def run_all():
    """跑全部断言（锁单线程：极小模型 + 多核机器 ⇒ 线程调度开销远大于计算本身）。"""
    prev = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        return _checks()
    finally:
        torch.set_num_threads(prev)


def _checks():
    FAILED.clear()
    ids, tgt, table = make_case()
    n = 2
    weight = 8.0

    print("=" * 92)
    print("T1 通道①（推理期 decode_bias）：挂上表槽 ⇒ 模型输出真的变了")
    print("=" * 92)
    model = dense_toy(seed=0)
    man = declare(model, name="table_slot")
    base = model(ids).logits.detach().clone()

    spec = make_spec(channel="both", weight=weight, n=n)
    slot = TableSlot(spec, table=table)
    slot.attach(model, man)
    out = model(ids).logits

    chk("T1.1 挂上表槽后 logits 变了（表真的改了输出）",
        not torch.equal(out.detach(), base), "两者完全相同")
    hits = hit_positions(ids, table, n)
    chk("T1.2 表在测试序列上有命中位置", len(hits) > 0, "命中 0 个")
    delta = out.detach() - base
    chk("T1.3 偏置**只**加在表内后继上（表外的 logits 一位没动）",
        all(abs(float(delta[0, t, j])) < 1e-6
            for (t, succ) in hits for j in range(base.shape[-1]) if j not in succ),
        "有表外位置被改动了")
    chk("T1.4 表内后继的 logit 增加了 weight",
        all(abs(float(delta[0, t, s]) - weight) < 1e-6 for (t, succ) in hits for s in succ),
        "增量 %s" % [round(float(delta[0, t, s]), 4) for (t, succ) in hits[:3] for s in succ[:2]])
    argmax = out.detach()[0].argmax(-1)
    frac = float(np.mean([int(argmax[t]) in succ for (t, succ) in hits])) if hits else 0.0
    chk("T1.5 命中位置的 top-1 落进表的后继集合（输出分布被表改写）",
        frac > 0.9, "命中率 %.2f" % frac)

    print()
    print("=" * 92)
    print("T2 可开关：detach() 后输出逐位回到挂载前")
    print("=" * 92)
    slot.detach()
    after = model(ids).logits
    chk("T2.1 detach 后 logits 与挂载前**逐位相同**",
        bitwise_equal(after, base), "max|Δ| = %s" % float((after - base).abs().max()))
    chk("T2.2 detach 后槽不再挂着", not slot.attached_modules, slot.attached_modules)
    slot.attach(model, man)
    again = model(ids).logits
    chk("T2.3 重新挂上后又是改写过的输出（挂/卸可重复）",
        not torch.equal(again.detach(), base), "重挂后与基线相同")
    slot.detach()

    print()
    print("=" * 92)
    print("T3 通道②（训练期 target_aux）：目标侧加项")
    print("=" * 92)
    m2 = dense_toy(seed=0)
    man2 = declare(m2, name="table_slot_aux")
    s2 = TableSlot(make_spec(channel="both", weight=1.0, n=n), table=table)
    s2.attach(m2, man2)
    m2.zero_grad(set_to_none=True)
    o2 = m2(ids)
    aux = s2.aux_term(tgt, o2)
    chk("T3.1 aux_term 是标量", aux.dim() == 0, tuple(aux.shape))
    chk("T3.2 aux_term 有限", bool(torch.isfinite(aux)), float(aux))
    chk("T3.3 aux_term 可微（requires_grad）", bool(aux.requires_grad), aux.requires_grad)
    aux.backward()
    g = m2.lm_head.weight.grad
    chk("T3.4 backward() 不报错且梯度落到了模型参数",
        g is not None and float(g.abs().sum()) > 0,
        "grad=%s" % (None if g is None else float(g.abs().sum())))
    chk("T3.5 aux_term 非零（表在目标侧真的在起作用）", float(aux) != 0.0, float(aux))
    chk("T3.6 aux_term 的上下文与推理期一致（同一批上下文）",
        s2.n_hit > 0 and s2.n_lookups > 0, s2.stats_dict())

    print()
    print("=" * 92)
    print("T4 可计量：槽的 bundle（自带口径，缺口径会被 validate 拒收）")
    print("=" * 92)
    b = s2.stats()
    errs = b.validate()
    chk("T4.1 槽的 bundle 通过 Bundle.validate()", not errs, errs)
    chk("T4.2 bundle key = slot.table.<slot_key>", b.key == "slot.table.ngram.synth", b.key)
    chk("T4.3 口径自带（estimator/rowset/aggregation/scope）",
        b.caliber.estimator != "?" and b.caliber.rowset != "?"
        and b.caliber.aggregation != "?" and b.caliber.scope == "n/a", b.caliber.to_dict())
    sd = s2.stats_dict()
    chk("T4.4 量到了命中位置数 / 加偏置的 token 数 / 偏置总量",
        sd["positions_hit"] > 0 and sd["biased_tokens"] > 0 and sd["bias_total"] > 0, sd)
    chk("T4.5 bundle 是可入库的 Bundle（value 为数值向量）",
        isinstance(b, Bundle) and isinstance(b.value, np.ndarray) and b.value.ndim == 1,
        type(b.value))

    print()
    print("=" * 92)
    print("T5 通道可单独关：decode_bias / target_aux 各自独立")
    print("=" * 92)
    # 只开推理期通道
    mb = dense_toy(seed=0)
    manb = declare(mb, name="only_decode")
    base_b = mb(ids).logits.detach().clone()
    sb = TableSlot(make_spec(channel="decode_bias", weight=weight, n=n), table=table)
    sb.attach(mb, manb)
    out_b = mb(ids).logits
    chk("T5.1 channel='decode_bias'：attach 改了 logits（推理通道在生效）",
        not torch.equal(out_b.detach(), base_b), "两者完全相同")
    aux_b = sb.aux_term(tgt, mb(ids))
    chk("T5.2 channel='decode_bias'：aux_term 仍可算（标量/有限/可微）",
        aux_b.dim() == 0 and bool(torch.isfinite(aux_b)) and bool(aux_b.requires_grad),
        "dim=%s finite=%s grad=%s" % (aux_b.dim(), bool(torch.isfinite(aux_b)), aux_b.requires_grad))
    chk("T5.3 channel='decode_bias'：目标侧通道已关（aux_term 恒 0）",
        float(aux_b) == 0.0, float(aux_b))
    # 只开训练期通道
    ma = dense_toy(seed=0)
    mana = declare(ma, name="only_aux")
    base_a = ma(ids).logits.detach().clone()
    sa = TableSlot(make_spec(channel="target_aux", weight=1.0, n=n), table=table)
    sa.attach(ma, mana)
    out_a = ma(ids).logits
    chk("T5.4 channel='target_aux'：**不改** logits（推理通道关着）",
        bitwise_equal(out_a.detach(), base_a),
        "max|Δ| = %s" % float((out_a.detach() - base_a).abs().max()))
    aux_a = sa.aux_term(tgt, out_a)
    chk("T5.5 channel='target_aux'：aux_term 非零（训练通道在生效）",
        float(aux_a) != 0.0, float(aux_a))

    print()
    print("=" * 92)
    print("T6 角色化：输出头改了名照样挂得上（不写死架构专属路径）")
    print("=" * 92)
    mr = renamed_toy(seed=0)
    manr = declare(mr, name="renamed")
    from atlas_runtime.output_head import observe
    witness = observe(mr, manr, {"inputs": {"input_ids": ids}}, "cpu")
    chk("T6.1 改名输出头由一次实际前向确认",
        witness["matching_visits"] == [{"module":"output_projection", "visit":1}], witness)
    base_r = mr(ids).logits.detach().clone()
    sr = TableSlot(make_spec(channel="both", weight=weight, n=n), table=table)
    sr.attach(mr, manr)
    out_r = mr(ids).logits
    chk("T6.2 改名后照样改写 logits（角色化挂载有效）",
        not torch.equal(out_r.detach(), base_r), "两者完全相同")
    chk("T6.3 直接编辑返回的 logits",
        sr.attached_modules == ["<root>"], sr.attached_modules)

    print()
    print("=" * 92)
    print("T7 统一入口：corpus.NgramTable 形态 + SlotRegistry 装载")
    print("=" * 92)
    rows = [CorpusRow(tokens=ids[0].tolist(), chapter_id="ch000", sample_id="s0")]
    nt = NgramTable(rows, n=n)
    mn = dense_toy(seed=0)
    mann = declare(mn, name="ngram_form")
    base_n = mn(ids).logits.detach().clone()
    sn = TableSlot(make_spec(channel="both", weight=weight, n=n), table=nt)
    sn.attach(mn, mann)
    out_n = mn(ids).logits
    chk("T7.1 表形态 corpus.NgramTable 也能生效", not torch.equal(out_n.detach(), base_n),
        "两者完全相同")
    reg = SlotRegistry()
    spec_r = make_spec(channel="both", weight=weight, n=n, key="ngram.registry")
    reg.register(spec_r, builder=lambda s: TableSlot(s, table=table))
    mr2 = dense_toy(seed=0)
    manr2 = declare(mr2, name="registry")
    base_r2 = mr2(ids).logits.detach().clone()
    inst = reg.load("ngram.registry", mr2, manr2)
    chk("T7.2 走 SlotRegistry 装载（与 LoRA 槽同一条统一入口）",
        inst.kind == "table" and bool(inst.attached_modules),
        "%s / %s" % (inst.kind, inst.attached_modules))
    chk("T7.3 槽声明自带四要素（挂哪/生效/可见/计量）",
        all(k in inst.summary() for k in ("attach", "effect", "visible", "metric")),
        inst.summary())
    reg.detach_all()
    chk("T7.4 registry 统一卸载后输出逐位回到挂载前",
        bitwise_equal(mr2(ids).logits, base_r2), "卸载后仍有残留钩子")

    return list(FAILED)


def main():
    failed = run_all()
    print()
    print("=" * 92)
    if failed:
        print("RESULT: FAIL %d -> %s" % (len(failed), failed))
        return 1
    print("RESULT: ALL PASS")
    return 0


def test_table_slot():
    """pytest 入口：跑同一套断言。"""
    failed = run_all()
    assert not failed, "失败项: %s" % failed


if __name__ == "__main__":
    sys.exit(main())
