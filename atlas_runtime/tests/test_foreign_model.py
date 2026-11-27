#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""atlas_runtime 自检之「任何模型进来」：**真实 HF 家族**（离线构造，不下载权重）

之前只用自制玩具（dense / MoE）证明过架构无关；这里用 **transformers 里真实的家族实现**
（随机初始化的极小实例，零下载）再证一次：

  llama    : RMSNorm + SwiGLU + GQA（Llama 家族）
  mixtral  : **真 MoE**（router + 4 个专家，Mixtral 家族）
  gpt2     : LayerNorm + **Conv1D 融合投影** + tied embedding（GPT-2 家族）
  qwen2    : RMSNorm + SwiGLU + bias（GQA，Qwen2 家族）

验收点：
  F1 每个家族都能**自己声明自己**（角色表 / 参数量 / 前向方程 / 哈希）
  F2 角色判定不靠名字：mixtral 的 router+expert 被认出来；gpt2 的 Conv1D 家族也被认出来
  F3 **同一批判据**在四个家族上都能求值（判据与探针源码零改动）
  F4 探针在「拿不到 q/k/v」的家族（gpt2 融合投影）上**不崩**，只是少出 bundle
  F5 声明层/判据层源码里没有模型专属记号

零 GPU、CPU、秒级。
"""
import os
import re
import sys
import tempfile

PKG_PARENT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PKG_PARENT)

import numpy as np                                              # noqa: E402
import torch                                                    # noqa: E402

from atlas_runtime.contract import Caliber, Snapshot             # noqa: E402
from atlas_runtime.criteria import builtins                     # noqa: E402
from atlas_runtime.criteria.core import judge_all                # noqa: E402
from atlas_runtime.declaration import declare, equation_text     # noqa: E402
from atlas_runtime.probes.base import Batch, ProbeContext, ProbeRegistry   # noqa: E402
from atlas_runtime.probes.readout import ReadoutProbe           # noqa: E402

FAILED = []


def chk(name, cond, detail=""):
    print(("  PASS  " if cond else "  FAIL  ") + name + ("" if cond else "   << " + str(detail)[:220]))
    if not cond:
        FAILED.append(name)


def build_families():
    from transformers import (LlamaConfig, LlamaForCausalLM, MixtralConfig, MixtralForCausalLM,
                              GPT2Config, GPT2LMHeadModel, Qwen2Config, Qwen2ForCausalLM)
    V, H, L = 128, 32, 2
    fams = []
    fams.append(("llama", LlamaForCausalLM(LlamaConfig(
        vocab_size=V, hidden_size=H, intermediate_size=2 * H, num_hidden_layers=L,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64))))
    fams.append(("mixtral", MixtralForCausalLM(MixtralConfig(
        vocab_size=V, hidden_size=H, intermediate_size=2 * H, num_hidden_layers=L,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
        num_local_experts=4, num_experts_per_tok=2))))
    fams.append(("gpt2", GPT2LMHeadModel(GPT2Config(
        vocab_size=V, n_embd=H, n_layer=L, n_head=4, n_positions=64, n_inner=2 * H))))
    fams.append(("qwen2", Qwen2ForCausalLM(Qwen2Config(
        vocab_size=V, hidden_size=H, intermediate_size=2 * H, num_hidden_layers=L,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
        tie_word_embeddings=False))))
    out = []
    for name, m in fams:
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        out.append((name, m))
    return out


def make_batch(vocab=128, T=32, seed=0):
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
    print("=" * 92)
    print("F1/F2 真实家族自己声明自己")
    print("=" * 92)
    fams = build_families()
    mans = {}
    for name, m in fams:
        man = declare(m, name=name)
        mans[name] = man
        roles = man.get("roles", {})
        # 纯 MoE 家族没有稠密 MLP ⇒ mlp-like 或 moe-expert 二者其一即可
        chk("%-9s 有角色表（attn/前馈或专家/norm/embed/lm_head）" % name,
            all(r in roles for r in ("attention-like", "norm-like", "embed-like", "lm_head"))
            and ("mlp-like" in roles or "moe-expert" in roles), str(list(roles)))
        chk("%-9s 参数量 > 0 且有权重哈希" % name,
            man.get("n_params", 0) > 0 and bool(man.get("weight_hash")))
        chk("%-9s 自动导出前向方程" % name, len(man.get("equations", [])) > 0)
        print("      角色: %s" % {k: len(v) for k, v in roles.items()})
    # MoE 专项
    mm = mans["mixtral"]
    chk("mixtral 的 router 被认出来（moe-router）", "moe-router" in mm["roles"], str(list(mm["roles"])))
    chk("mixtral 的专家被认出来（moe-expert）", "moe-expert" in mm["roles"], str(list(mm["roles"])))
    chk("mixtral 的 capability.is_moe = True", mm["capabilities"].get("is_moe") is True,
        str(mm["capabilities"]))
    chk("mixtral 的 expert 数被读出", mm["capabilities"].get("n_experts") == 4,
        str(mm["capabilities"].get("n_experts")))
    # 稠密家族不该有 moe
    for name in ("llama", "gpt2", "qwen2"):
        chk("%-9s 不该有 moe-router" % name, "moe-router" not in mans[name]["roles"],
            str(list(mans[name]["roles"])))
    print()
    print("  mixtral 前向方程样例：")
    for line in equation_text(mm).split("\n")[:6]:
        print("   ", line)

    print()
    print("=" * 92)
    print("F3/F4 同一批判据在四个家族上求值（探针遇到拿不到 q/k/v 的家族不崩）")
    print("=" * 92)
    crits = builtins.all_criteria()
    for name, m in fams:
        man = mans[name]
        reg = ProbeRegistry()
        reg.register(ReadoutProbe())
        batch = make_batch()
        ctx = ProbeContext(m, man, batch, device="cpu", snapshot_id="foreign_" + name,
                           script="tests", model_hash=man.get("weight_hash", ""))
        try:
            bundles = reg.run(ctx)
        except Exception as e:
            chk("%-9s 探针不崩" % name, False, "%s: %s" % (type(e).__name__, e))
            continue
        chk("%-9s 探针产出 readout.hit" % name,
            any(b.key == "readout.hit" for b in bundles), str([b.key for b in bundles])[:120])
        snap = Snapshot(tempfile.mkdtemp(), "foreign_" + name, {"model": name})
        for b in bundles:
            snap.put(b)
        js = judge_all(snap, crits)
        ok = [j for j in js if j.status == "ok"]
        chk("%-9s 同一批判据出判决（%d 条 ok）" % (name, len(ok)), len(ok) > 0,
            str([(j.criterion, j.reason) for j in js][:3]))

    print()
    print("=" * 92)
    print("F5 声明层/判据层无模型专属记号")
    print("=" * 92)
    pkg = os.path.join(PKG_PARENT, "atlas_runtime")
    # 禁：**家族名**与**本项目专属路径**；通用 HF 投影名（down_proj 等）是角色签名的一部分，不禁
    for f in ("declaration.py", "criteria/builtins.py"):
        src = open(os.path.join(pkg, f), encoding="utf-8").read()
        bad = [b for b in ("qwen", "mixtral", "gpt2", "llama_for", "bonsai", "Qwen3",
                           "linear_attn", "self_attn", "gdn_idx", "attn_idx")
               if b in src.lower()]
        chk("%-24s 无模型/项目专属记号" % f, not bad, str(bad))

    print()
    print("=" * 92)
    if FAILED:
        print("RESULT: FAIL %d -> %s" % (len(FAILED), FAILED))
        return 1
    print("RESULT: ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
