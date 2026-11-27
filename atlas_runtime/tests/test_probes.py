#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""atlas_runtime 自检：角色化注意力 / 搬运探针（零 GPU，CPU，秒级）

T7  角色化注意力剖面：dense 与 MoE 上都跑得出 bundle；段份额自洽（12 段求和 ≈ 1）
T8  角色化搬运剖面：自搬运 / 线性可预测性 / 外部槽增量（LoRA 口径：逐 token 再平均）
T9  确定性：同一 snapshot 两次探针结果完全一致
T10 契约自检：口径 / 溯源 / 轴长对齐（Bundle.validate 全过）
T11 架构无关：探针源码里没有模型专属记号
"""
import math
import os
import sys
import tempfile

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# 这台机器有 128 核；torch 默认按核开线程，微小算子反而被线程同步拖慢（单次 linear 0.3s）。
# 自检是「秒级」目标 ⇒ 固定单线程。
torch.set_num_threads(1)

PKG_PARENT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PKG_PARENT)

from atlas_runtime.contract import Bundle, Caliber, Snapshot
from atlas_runtime.declaration import declare
from atlas_runtime.probes.attention import AttentionProbe
from atlas_runtime.probes.base import Batch, ProbeContext, ProbeRegistry
from atlas_runtime.probes.transport import TransportProbe
from atlas_runtime.synth import ToyConfig, ToyMLP, dense_toy, moe_toy

FAILED = []


# ------------------------------------------------------- 独立复算（钉住「口径」本身）
def ref_seg_profile(model, batch):
    """**独立复算**段份额：层平均 → 12 个位置 bin 等权平均（既有实现口径）。

    刻意不复用探针里的任何代码路径：钩子取 q/k/v → 手写因果 softmax → 头均值 →
    12 个 bin 内位置等权平均 → 层平均。用来钉住「口径」本身。
    返回 (per_bin[12, n_seg], share[n_seg])。
    """
    man = declare(model)
    mods = dict(model.named_modules())
    names = list(man["roles"]["attention-like"])
    caps = {}
    handles = []
    for nm in names:
        m = mods[nm]
        for key, attr in (("q", "q_proj"), ("k", "k_proj"), ("v", "v_proj")):
            def mk(key=key, nm=nm):
                def fn(mod, inp, out):
                    caps[(nm, key)] = out.detach()
                return fn
            handles.append(getattr(m, attr).register_forward_hook(mk()))
    with torch.no_grad():
        model(input_ids=batch.input_ids)
    for h in handles:
        h.remove()

    cfg = man.get("config") or {}
    H = int(cfg["num_attention_heads"])
    KV = int(cfg["num_key_value_heads"])
    D = int(cfg.get("head_dim") or cfg["hidden_size"] // H)
    n_seg = len(batch.seg_names)
    seg = batch.seg_ids
    lab = torch.where((seg >= 0) & (seg < n_seg), seg, torch.full_like(seg, n_seg))
    onehot = F.one_hot(lab, n_seg + 1).float()
    B, T = batch.input_ids.shape
    edges = (np.arange(13) * T) // 12
    per_layer = []
    for nm in names:
        q = caps[(nm, "q")].float().view(B, T, H, D).transpose(1, 2)
        k = caps[(nm, "k")].float().view(B, T, KV, D).transpose(1, 2)
        rep = H // KV
        k = k.repeat_interleave(rep, dim=1)
        sc = (q @ k.transpose(-1, -2)) / math.sqrt(D)
        sc = sc.masked_fill(torch.triu(torch.ones(T, T, dtype=torch.bool), 1), float("-inf"))
        p = sc.softmax(-1)
        share = torch.einsum("bhts,bsk->bhtk", p, onehot).mean(1)[0]      # [T, K] 头均值
        per_layer.append(torch.stack([share[int(edges[i]):int(edges[i + 1])].mean(0)
                                      for i in range(12)]))              # [12, K]
    per_bin = torch.stack(per_layer).mean(0)                            # [12, K] 层平均
    return per_bin[:, :n_seg].numpy(), per_bin.mean(0)[:n_seg].numpy()


# --------------------------------------------------- q 投影 = q 与 gate 拼接的参照模型
class GatedAttention(nn.Module):
    """q 投影输出 = q 与 gate 拼接（out_features = 2*heads*head_dim）。"""

    def __init__(self, cfg, gated=True):
        super().__init__()
        self.num_heads = cfg.num_attention_heads
        self.num_kv = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.scaling = 1.0 / math.sqrt(self.head_dim)
        h = cfg.hidden_size
        self.gated = gated
        self.q_proj = nn.Linear(h, (2 if gated else 1) * self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(h, self.num_kv * self.head_dim, bias=False)
        self.v_proj = nn.Linear(h, self.num_kv * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, h, bias=False)

    def forward(self, x):
        B, T, _ = x.shape
        if self.gated:
            # 头内交错：每头前半 = q，后半 = gate
            q, gate = self.q_proj(x).view(B, T, self.num_heads, self.head_dim * 2).chunk(2, dim=-1)
        else:
            q = self.q_proj(x).view(B, T, self.num_heads, self.head_dim)
            gate = None
        q = q.transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.num_kv, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.num_kv, self.head_dim).transpose(1, 2)
        if self.num_kv != self.num_heads:
            rep = self.num_heads // self.num_kv
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = self.o_proj(a.transpose(1, 2).reshape(B, T, -1))
        # gate 只作用在**输出**上（不改注意力权重）；这里不施加，
        # 好让 gated 版与普通版在残差流上也完全等价 ⇒ 段份额可逐位对比。
        _ = gate
        return out


class GatedLayer(nn.Module):
    def __init__(self, cfg, gated=True):
        super().__init__()
        self.self_attn = GatedAttention(cfg, gated)
        self.post_attention_layernorm = nn.LayerNorm(cfg.hidden_size)
        self.mlp = ToyMLP(cfg)
        self.input_layernorm = nn.LayerNorm(cfg.hidden_size)

    def forward(self, x):
        x = x + self.self_attn(self.input_layernorm(x))
        x = x + self.post_attention_layernorm(self.mlp(x))
        return x


class _Out:
    def __init__(self, logits):
        self.logits = logits


class RMSNorm(nn.Module):
    """对最后一维做 RMS 归一（attention 里的 q/k 归一就是这个形状）。"""

    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        v = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return (v * self.weight.float()).to(x.dtype)


class Rotary(nn.Module):
    """旋转位置嵌入模块（**类名带 rotary ⇒ 探针按结构签名认出**）。"""

    def __init__(self, dim, base=10000.0):
        super().__init__()
        self.inv = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))

    def forward(self, position_ids):
        freqs = position_ids.float()[..., None] * self.inv[None, None, :]
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos(), emb.sin()


def _rope_apply(x, cos, sin):
    """rotate_half 约定：x*cos + rotate_half(x)*sin（cos/sin 覆盖整个 head_dim）。"""
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return x * cos + torch.cat((-x2, x1), dim=-1) * sin


class RopeAttention(nn.Module):
    """q 投影 = q 与 gate 拼接 + q/k 归一 + 旋转位置嵌入（混合架构里的全注意力层长这样）。"""

    def __init__(self, cfg):
        super().__init__()
        self.num_heads = cfg.num_attention_heads
        self.num_kv = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.scaling = 1.0 / math.sqrt(self.head_dim)
        h = cfg.hidden_size
        self.q_proj = nn.Linear(h, self.num_heads * self.head_dim * 2, bias=False)
        self.k_proj = nn.Linear(h, self.num_kv * self.head_dim, bias=False)
        self.v_proj = nn.Linear(h, self.num_kv * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, h, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)

    def forward(self, x, position_embeddings=None, **kw):
        B, T, _ = x.shape
        q, _gate = self.q_proj(x).view(B, T, self.num_heads, self.head_dim * 2).chunk(2, dim=-1)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(B, T, self.num_kv, self.head_dim)).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.num_kv, self.head_dim).transpose(1, 2)
        if self.num_kv != self.num_heads:
            rep = self.num_heads // self.num_kv
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        if position_embeddings is not None:
            cos, sin = position_embeddings
            q = _rope_apply(q, cos, sin)
            k = _rope_apply(k, cos, sin)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(a.transpose(1, 2).reshape(B, T, -1))


class RopeLayer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.self_attn = RopeAttention(cfg)
        self.rotary = Rotary(cfg.head_dim)
        self.post_attention_layernorm = nn.LayerNorm(cfg.hidden_size)
        self.mlp = ToyMLP(cfg)
        self.input_layernorm = nn.LayerNorm(cfg.hidden_size)

    def forward(self, x, position_ids):
        cos, sin = self.rotary(position_ids)
        x = x + self.self_attn(self.input_layernorm(x), position_embeddings=(cos, sin))
        x = x + self.post_attention_layernorm(self.mlp(x))
        return x


class RopeToyLM(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.config = cfg
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.model.layers = nn.ModuleList([RopeLayer(cfg) for _ in range(cfg.num_hidden_layers)])
        self.model.norm = nn.LayerNorm(cfg.hidden_size)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

    def forward(self, input_ids=None, **kw):
        pos = torch.arange(input_ids.shape[1], device=input_ids.device)[None]
        x = self.model.embed_tokens(input_ids)
        for l in self.model.layers:
            x = l(x, pos)
        return _Out(self.lm_head(self.model.norm(x)))


class GatedToyLM(nn.Module):
    def __init__(self, cfg, gated=True):
        super().__init__()
        self.config = cfg
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.model.layers = nn.ModuleList([GatedLayer(cfg, gated)
                                           for _ in range(cfg.num_hidden_layers)])
        self.model.norm = nn.LayerNorm(cfg.hidden_size)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

    def forward(self, input_ids=None, **kw):
        x = self.model.embed_tokens(input_ids)
        for l in self.model.layers:
            x = l(x)
        return _Out(self.lm_head(self.model.norm(x)))


def make_gated_pair(seed=3):
    """造一对等价模型：gated（q 投影 = q+gate 拼接）与 plain（只有 q）。

    两者注意力权重必须完全一样（gate 只作用在输出上）⇒ 段份额必须逐位相等；
    若探针把 q/gate 拆错（而不是按头内交错拆），这个等式立刻破。
    """
    torch.manual_seed(seed)
    cfg = ToyConfig(num_experts=0)
    g = GatedToyLM(cfg, gated=True)
    p = GatedToyLM(cfg, gated=False)
    H, D = cfg.num_attention_heads, cfg.head_dim
    idx = torch.cat([torch.arange(h * 2 * D, h * 2 * D + D) for h in range(H)])
    sd_g = g.state_dict()
    newp = {}
    for k, v in p.state_dict().items():
        # q 投影的**输出维**是交错的：每头 [q(D), gate(D)] ⇒ 取每头前半
        newp[k] = sd_g[k][idx, :] if k.endswith("q_proj.weight") else sd_g[k]
    p.load_state_dict(newp)
    return g, p



def chk(name, cond, detail=""):
    if cond:
        print("  PASS  %s" % name)
    else:
        print("  FAIL  %s  %s" % (name, detail))
        FAILED.append(name)


def make_batch(vocab=64, T=144, n_seg=12, per=12, seed=0):
    """12 段（与既有实现的段数同口径）+ 末段为被评测正文。"""
    torch.manual_seed(seed)
    ids = torch.randint(0, vocab, (1, T))
    tgt = torch.roll(ids, -1, dims=1)
    seg = (torch.arange(T) // per).clamp(max=n_seg - 1).unsqueeze(0)
    pos = torch.zeros(1, T, dtype=torch.bool)
    pos[0, T - per:] = True
    return Batch(sample_id="s0", input_ids=ids, target_ids=tgt, seg_ids=seg,
                 seg_names=["seg%d" % i for i in range(n_seg)], positions=pos,
                 extra={"rowset": "synth", "scope": "n/a"})


def run_probes(model, batch, sid="snap", slot_deltas=None, which=("attn", "transport")):
    man = declare(model, name=type(model).__name__)
    reg = ProbeRegistry()
    if "attn" in which:
        reg.register(AttentionProbe())
    if "transport" in which:
        reg.register(TransportProbe())
    ctx = ProbeContext(model, man, batch, device="cpu", snapshot_id=sid,
                       script="tests", model_hash=man.get("weight_hash", ""))
    if slot_deltas is not None:
        ctx.cache["slot_deltas"] = slot_deltas
    bundles = reg.run(ctx)
    snap = Snapshot(tempfile.mkdtemp(), sid, {"model": type(model).__name__})
    for b in bundles:
        snap.put(b)          # put() 内含 validate()：不过自检就拒收
    snap.save()
    return man, snap, bundles


def same(a, b):
    a = np.asarray(a)
    b = np.asarray(b)
    return a.shape == b.shape and bool(np.array_equal(a, b))


def check_spec(model, snap):
    """规格表 vs 真实投影形状（独立于探针内部的推导逻辑再验一遍）。"""
    mods = dict(model.named_modules())
    spec = np.asarray(snap.get("attn.spec").value)
    layers = snap.get("attn.spec").axes["layer"].labels
    ok_q, ok_k = True, True
    for i, nm in enumerate(layers):
        ch = {}
        for cn, c in mods[nm].named_modules():
            if cn:
                ch.setdefault(cn.rsplit(".", 1)[-1], c)
        qp = ch.get("q_proj") or next((v for k, v in ch.items() if k.startswith("q")), None)
        kp = ch.get("k_proj") or next((v for k, v in ch.items() if k.startswith("k")), None)
        heads, kv, hd = spec[i, 0], spec[i, 1], spec[i, 2]
        if qp is not None:
            ok_q = ok_q and (qp.out_features == heads * hd or qp.out_features == 2 * heads * hd)
        if kp is not None:
            ok_k = ok_k and (kp.out_features == kv * hd)
    return ok_q, ok_k


def main():
    print("=" * 90)
    print("T7 角色化注意力剖面（dense / MoE）")
    print("=" * 90)
    batch = make_batch()
    d = dense_toy()
    mo = moe_toy()
    _, sd, bd = run_probes(d, batch, "snap_dense")
    _, sm, bm = run_probes(mo, batch, "snap_moe")
    for tag, model, snap in (("dense", d, sd), ("moe", mo, sm)):
        chk("%s 出 attn.seg_share" % tag, snap.has("attn.seg_share"))
        chk("%s 出 attn.seg_layer" % tag, snap.has("attn.seg_layer"))
        chk("%s 出 attn.entropy" % tag, snap.has("attn.entropy"))
        chk("%s 出 attn.spec" % tag, snap.has("attn.spec"))
        v = np.asarray(snap.get("attn.seg_share").value)
        chk("%s 段轴长度 = 段名数" % tag,
            len(snap.get("attn.seg_share").axes["segment"].labels) == len(v) == 12,
            str(v.shape))
        chk("%s 段份额求和 ≈ 1（1e-6）" % tag, abs(float(v.sum()) - 1.0) < 1e-6,
            "sum=%.12f" % float(v.sum()))
        chk("%s 段份额非负" % tag, bool((v >= -1e-9).all()), str(v))
        lay = np.asarray(snap.get("attn.seg_layer").value)
        n_attn = len(snap.get("attn.seg_layer").axes["layer"].labels)
        chk("%s 逐层矩阵行数 = attention-like 模块数" % tag, lay.shape[0] == n_attn,
            "%s vs %s" % (lay.shape, n_attn))
        chk("%s 层均值 ≈ 总体份额（口径自洽）" % tag,
            np.allclose(lay.mean(0), v, atol=1e-9), str(lay.mean(0) - v))
        chk("%s 熵有限且非负" % tag,
            np.isfinite(snap.get("attn.entropy").value) and
            snap.get("attn.entropy").value >= 0.0,
            str(snap.get("attn.entropy").value))
        ok_q, ok_k = check_spec(model, snap)
        chk("%s 规格表：heads×head_dim 与 q 投影输出自洽（含 q+gate 合并）" % tag, ok_q,
            str(np.asarray(snap.get("attn.spec").value)))
        chk("%s 规格表：kv_heads×head_dim 与 k 投影输出自洽" % tag, ok_k,
            str(np.asarray(snap.get("attn.spec").value)))
    # 无段轴 ⇒ 跳过段相关 bundle，其余照出
    nb = make_batch()
    nb.seg_ids, nb.seg_names = None, []
    _, snap_ns, _ = run_probes(d, nb, "snap_noseg", which=("attn",))
    chk("无段轴时不产出段 bundle", not snap_ns.has("attn.seg_share"))
    chk("无段轴时仍产出熵", snap_ns.has("attn.entropy"))

    print()
    print("=" * 90)
    print("T8 角色化搬运剖面（dense / MoE）")
    print("=" * 90)
    for tag, snap in (("dense", sd), ("moe", sm)):
        chk("%s 出 transport.self_cos" % tag, snap.has("transport.self_cos"))
        chk("%s 出 transport.pred_cos" % tag, snap.has("transport.pred_cos"))
        chk("%s 出 transport.pred_r2" % tag, snap.has("transport.pred_r2"))
        chk("%s 出 transport.modules 矩阵" % tag, snap.has("transport.modules"))
        sc = np.asarray(snap.get("transport.self_cos").value)
        chk("%s 自搬运余弦在 [-1,1]" % tag, bool(((sc >= -1.0001) & (sc <= 1.0001)).all()), str(sc))
        pc = np.asarray(snap.get("transport.pred_cos").value)
        chk("%s 线性可预测余弦有限" % tag, bool(np.isfinite(pc).all()), str(pc))
        m = np.asarray(snap.get("transport.modules").value)
        chk("%s 搬运矩阵行数 = 被测模块数" % tag,
            m.shape[0] == len(snap.get("transport.modules").axes["module"].labels), str(m.shape))
        chk("%s 无外部槽时不产出 slot bundle" % tag, not snap.has("transport.slot_ratio"))

    # 外部槽增量（LoRA 口径）：一个模块给零增量、一个给非零增量 ⇒ 一次前向验两种情形
    hid = 32
    torch.manual_seed(7)
    slot = {"model.layers.0.self_attn": torch.zeros(1, 144, hid),
            "model.layers.0.mlp": torch.randn(1, 144, hid) * 0.01}
    _, snap_sl, _ = run_probes(d, batch, "snap_slot", slot_deltas=slot)
    chk("有槽增量时产出 transport.slot_ratio", snap_sl.has("transport.slot_ratio"))
    chk("有槽增量时产出 transport.slot_cos", snap_sl.has("transport.slot_cos"))
    sr = np.asarray(snap_sl.get("transport.slot_ratio").value)
    scs = np.asarray(snap_sl.get("transport.slot_cos").value)
    mods_slot = snap_sl.get("transport.slot_ratio").axes["module"].labels
    i_zero, i_nz = mods_slot.index("model.layers.0.self_attn"), mods_slot.index("model.layers.0.mlp")
    chk("零增量 ⇒ slot_ratio = 0", float(sr[i_zero]) == 0.0, str(sr))
    chk("零增量 ⇒ slot_cos = 0", float(scs[i_zero]) == 0.0, str(scs))
    chk("非零增量 ⇒ slot_ratio > 0", float(sr[i_nz]) > 0.0, str(sr))
    fin = scs[np.isfinite(scs)]
    chk("slot_cos ∈ [-1,1]（只看有增量的模块）",
        len(fin) > 0 and bool(((fin >= -1.0001) & (fin <= 1.0001)).all()), str(scs))
    chk("无增量的模块记 NaN（不臆造）", bool(np.isnan(sr).any()), str(sr))

    print()
    print("=" * 90)
    print("T9 确定性：同一 snapshot 两次探针结果完全一致")
    print("=" * 90)
    _, sd2, _ = run_probes(d, batch, "snap_dense")
    keys = sorted(set(sd.keys()) & set(sd2.keys()))
    chk("两次产出同款 bundle", set(sd.keys()) == set(sd2.keys()),
        str(set(sd.keys()) ^ set(sd2.keys())))
    diff = [k for k in keys if not same(sd.get(k).value, sd2.get(k).value)]
    chk("逐 bundle 数值完全一致", not diff, str(diff))
    chk("content_hash 一致", sd.content_hash() == sd2.content_hash())

    print()
    print("=" * 90)
    print("T10 契约自检（口径 / 溯源 / 轴长对齐）")
    print("=" * 90)
    for tag, snap, bundles in (("dense", sd, bd), ("moe", sm, bm)):
        bad = [(b.key, b.validate()) for b in bundles if b.validate()]
        chk("%s 全部 bundle 通过 Bundle.validate" % tag, not bad, str(bad))
        chk("%s bundle 带口径（估计器/行集）" % tag,
            all(b.caliber.estimator != "?" and b.caliber.rowset != "?" for b in bundles))
        chk("%s bundle 带溯源（脚本/快照）" % tag,
            all(b.provenance.script == "tests" and b.provenance.snapshot_id != "" for b in bundles))
        mis = []
        for b in bundles:
            pa = b.meta.get("primary_axis")
            if not pa or b.kind not in ("vector", "matrix"):
                continue
            if len(b.axes[pa].labels) != np.asarray(b.value).shape[0]:
                mis.append((b.key, pa))
        chk("%s 主轴长度 = 值首维" % tag, not mis, str(mis))
        chk("%s 快照可存可取" % tag, set(Snapshot.load(snap.root).keys()) == set(snap.keys()))

    print()
    print("=" * 90)
    print("T11 架构无关：探针源码无模型专属记号")
    print("=" * 90)
    banned = ["bonsai", "qwen", "Qwen3", "gdn", "linear_attn", "self_attn",
              "down_proj", "up_proj", "gate_proj", "last64", "正文"]
    for fn in ("attention.py", "transport.py"):
        src = open(os.path.join(PKG_PARENT, "atlas_runtime", "probes", fn),
                   encoding="utf-8").read()
        hit = [b for b in banned if b in src]
        chk("%s 无模型专属记号" % fn, not hit, str(hit))

    print()
    print("=" * 90)
    print("T12 口径独立复算（层平均 → 12 个位置 bin 等权平均）")
    print("=" * 90)
    ref_bin, ref_share = ref_seg_profile(d, batch)
    got_bin = np.asarray(sd.get("attn.seg_bin").value)
    got_share = np.asarray(sd.get("attn.seg_share").value)
    chk("段份额 ≡ 独立复算（层平均 ∘ 12 bin 等权）",
        np.allclose(got_share, ref_share, atol=1e-6),
        "got=%s ref=%s" % (got_share[:4], ref_share[:4]))
    chk("逐 bin 曲线 ≡ 独立复算", np.allclose(got_bin, ref_bin, atol=1e-6),
        "maxdiff=%.3g" % (float(np.max(np.abs(got_bin - ref_bin))) if got_bin.size else -1))
    chk("段份额 = 12 个 bin 的等权平均（bin 等权，不是按位置数加权）",
        np.allclose(got_share, got_bin.mean(0), atol=1e-9),
        "share=%s binmean=%s" % (got_share[:3], got_bin.mean(0)[:3]))
    oc = sd.get("attn.spec").meta.get("out_cos") or []
    chk("重算注意力与模型自身输出一致（out_cos ≈ 1）",
        bool(oc) and all(abs(float(c) - 1.0) < 1e-4 for c in oc), str(oc))
    chk("口径写明层平均 ∘ bin 等权",
        "mean_over_layers(mean_over_position_bins" in
        sd.get("attn.seg_share").caliber.aggregation,
        sd.get("attn.seg_share").caliber.aggregation)

    print()
    print("=" * 90)
    print("T13 q 投影 = q 与 gate 拼接（out_features = 2*heads*head_dim）")
    print("=" * 90)
    g, p = make_gated_pair()
    _, snap_g, _ = run_probes(g, batch, "snap_gated")
    _, snap_p, _ = run_probes(p, batch, "snap_plain")
    sg = np.asarray(snap_g.get("attn.seg_share").value)
    sp = np.asarray(snap_p.get("attn.seg_share").value)
    chk("gated 模型出段份额", snap_g.has("attn.seg_share"))
    chk("gated 段份额与等价普通模型逐位相等（拆法必须是头内交错）",
        np.allclose(sg, sp, atol=1e-9), "gated=%s plain=%s" % (sg[:4], sp[:4]))
    spec_g = np.asarray(snap_g.get("attn.spec").value)
    spec_p = np.asarray(snap_p.get("attn.spec").value)
    chk("gated 规格表标出 gated_q=1", bool(spec_g.size) and all(r[4] == 1.0 for r in spec_g),
        str(spec_g))
    chk("plain 规格表标出 gated_q=0", bool(spec_p.size) and all(r[4] == 0.0 for r in spec_p),
        str(spec_p))
    chk("gated 段份额求和 ≈ 1", abs(float(sg.sum()) - 1.0) < 1e-6, "sum=%.12f" % float(sg.sum()))

    print()
    print("=" * 90)
    print("T14 旋转位置嵌入 + q/k 归一 + q+gate 拼接（混合架构的全注意力层）")
    print("=" * 90)
    torch.manual_seed(11)
    cfg = ToyConfig(num_experts=0)
    rm = RopeToyLM(cfg)
    _, snap_r, _ = run_probes(rm, batch, "snap_rope")
    chk("rope 模型出 attn.seg_share", snap_r.has("attn.seg_share"))
    spec_r = np.asarray(snap_r.get("attn.spec").value)
    chk("rope 模型规格表：gated_q=1 且 qk_norm=1",
        bool(spec_r.size) and all(r[4] == 1.0 and r[5] == 1.0 for r in spec_r), str(spec_r))
    rope_src = [s.get("rope") for s in (snap_r.get("attn.spec").meta.get("spec") or [])]
    chk("rope 来源被记录（position_embeddings / rotary_module）",
        all(r in ("position_embeddings", "rotary_module") for r in rope_src), str(rope_src))
    oc_r = snap_r.get("attn.spec").meta.get("out_cos") or []
    chk("重算注意力与模型输出逐位一致（out_cos ≈ 1 ⇒ 旋转约定同款）",
        bool(oc_r) and all(abs(float(c) - 1.0) < 1e-4 for c in oc_r), str(oc_r))
    vr = np.asarray(snap_r.get("attn.seg_share").value)
    chk("rope 模型段份额求和 ≈ 1", abs(float(vr.sum()) - 1.0) < 1e-6, "sum=%.12f" % float(vr.sum()))

    print()
    print("=" * 90)
    if FAILED:
        print("RESULT: FAIL %d -> %s" % (len(FAILED), FAILED))
        return 1
    print("RESULT: ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
