#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""atlas_runtime 自检：注意力流探针（零 GPU，CPU，秒级）

T20 形状与轴：edge_keys/edge_valid/edge_weights = [层, query, k]，
    edge_mass/tail_mass = [层, query]，轴长与值首维一致，Bundle.validate 全过
T21 数值：权重 ∈ [0,1]、每个 query 的边权和 ≤ 1、key 位置 ≤ query 位置（因果）、
    key 为整数、tail_mass = 1 − 捕获质量
T22 口径独立复算：手写 causal softmax + 头均值 top-k ≡ 探针输出（1e-6）
T23 没有数据就不出数：缺角色 / 规格推不出 / 无被评测位置 ⇒ 不出 bundle、不出假值
T24 确定性：两次跑逐位一致
T25 top-k 可配：k=4 ⇒ 数组宽度 4
T26 架构无关：MoE 玩具模型同样跑得出（代码未改）
T27 三类字段分离：离散身份（edge_keys/edge_valid，int64）与连续量（weights/mass/tail_mass）
    分属不同 bundle；record bundle 显式带 aggregation_scope=per_sample
T28 top-k 截断：T < topk ⇒ 未观测名次 key=-1 / weight=NaN / valid=0
    （未观测 ≠ 零概率），tail_mass 单独记被截掉的质量
T29 合批回归：两条不同输入经 jobs.Aggregator 后，每条边仍带**原始整数** key_position；
    不存在任何非整数 key 编号；跨样本留存口径显式（per_sample + n_samples）；
    同一 (key, 样本) 加两次 ⇒ 报错（不覆盖、不平均）
"""
import math
import os
import sys
import tempfile

import numpy as np
import torch

# 微小算子 + 多线程反而更慢 ⇒ 固定单线程（秒级目标）
torch.set_num_threads(1)

PKG_PARENT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PKG_PARENT)

from atlas_runtime.contract import Snapshot
from atlas_runtime.declaration import declare
from atlas_runtime.jobs import Aggregator, run_rows
from atlas_runtime.probes.attn_flow import AttnFlowProbe
from atlas_runtime.probes.base import Batch, ProbeContext, ProbeRegistry
from atlas_runtime.synth import dense_toy, moe_toy

RECORD_KEYS = ("attnflow.edge_keys", "attnflow.edge_valid", "attnflow.edge_weights",
               "attnflow.edge_mass", "attnflow.tail_mass")

FAILED = []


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


def run_probe(model, batch, sid="snap", topk=8, manifest=None):
    man = manifest if manifest is not None else declare(model, name=type(model).__name__)
    reg = ProbeRegistry()
    reg.register(AttnFlowProbe())
    ctx = ProbeContext(model, man, batch, device="cpu", snapshot_id=sid,
                       script="tests", model_hash=man.get("weight_hash", ""))
    ctx.batch.extra["attnflow_topk"] = topk
    bundles = reg.run(ctx)
    snap = Snapshot(tempfile.mkdtemp(), sid, {"model": type(model).__name__})
    for b in bundles:
        snap.put(b)          # put() 内含 validate()：不过自检就拒收
    snap.save()
    return man, snap, bundles


# --------------------------------------------------- 独立复算（钉住「口径」本身）
def ref_flow(model, batch, topk=8):
    """**独立复算**注意力流：钩子取 q/k/v → 手写因果 softmax → 头均值 → top-k。

    刻意不复用探针里的任何计算路径（只共用「抓 q/k/v」这件事），
    用来钉住「边的权重 = 头均值 softmax 概率、key = 绝对位置」这个口径本身。
    返回 (每层的 (idx[nq,k], val[nq,k]), query 位置数组, 每层熵)。
    """
    man = declare(model)
    mods = dict(model.named_modules())
    names = list(man["roles"]["attention-like"])
    cfg = man["config"]
    H = int(cfg["num_attention_heads"])
    KV = int(cfg["num_key_value_heads"])
    D = int(cfg.get("head_dim") or cfg["hidden_size"] // H)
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

    B, T = batch.input_ids.shape
    tgt, pos = batch.target_ids, batch.positions
    ok = torch.zeros(T, dtype=torch.bool)
    ok[: T - 1] = (tgt[0, 1:] >= 0)
    if pos is not None:
        ok[: T - 1] = ok[: T - 1] & pos[0, 1:].bool()
    qidx = torch.nonzero(ok, as_tuple=False).squeeze(-1)

    layers, ents = [], []
    for nm in names:
        q = caps[(nm, "q")].float().view(B, T, H, D).transpose(1, 2)
        k = caps[(nm, "k")].float().view(B, T, KV, D).transpose(1, 2)
        rep = H // KV
        k = k.repeat_interleave(rep, dim=1)
        sc = (q @ k.transpose(-1, -2)) / math.sqrt(D)
        sc = sc.masked_fill(torch.triu(torch.ones(T, T, dtype=torch.bool), 1), float("-inf"))
        p = sc.softmax(-1)                       # [B,H,T,T]
        pm = p.mean(1)[0]                        # 头均值分布 [T,T]
        vals, idx = torch.topk(pm[qidx], topk, dim=-1)
        layers.append((idx.numpy(), vals.numpy()))
        e = -(p * p.clamp_min(1e-30).log()).sum(-1).mean(1)[0]   # 逐头熵 → 头均值
        ents.append(float(e[qidx].mean().item()))
    return layers, qidx.numpy(), ents


def main():
    print("=" * 90)
    print("T20 形状与轴（dense 玩具模型）")
    print("=" * 90)
    batch = make_batch()
    d = dense_toy()
    man, snap_main, bundles = run_probe(d, batch, "snap_dense")
    for k in RECORD_KEYS:
        chk("出 %s" % k, snap_main.has(k))
    chk("出 attnflow.entropy_layer", snap_main.has("attnflow.entropy_layer"))
    e = np.asarray(snap_main.get("attnflow.edge_keys").value)
    ax = snap_main.get("attnflow.edge_keys").axes
    n_layers = len(ax["layer"].labels)
    n_q = len(ax["query"].labels)
    v = np.asarray(snap_main.get("attnflow.edge_valid").value)
    ew = np.asarray(snap_main.get("attnflow.edge_weights").value)
    mass = np.asarray(snap_main.get("attnflow.edge_mass").value)
    tail = np.asarray(snap_main.get("attnflow.tail_mass").value)
    chk("不再产出混合 bundle attnflow.edges（离散/连续已分离）",
        not snap_main.has("attnflow.edges"), str([k for k in snap_main.keys() if "edge" in k]))
    chk("edge_keys 形状 = [层, query, k]",
        e.ndim == 3 and e.shape[0] == n_layers and e.shape[1] == n_q and e.shape[2] == 8,
        str(e.shape))
    chk("edge_valid / edge_weights 形状 = [层, query, k]",
        v.shape == e.shape and ew.shape == e.shape, "%s %s" % (v.shape, ew.shape))
    chk("edge_mass / tail_mass 形状 = [层, query]",
        mass.shape == (n_layers, n_q) and tail.shape == (n_layers, n_q),
        "%s %s" % (mass.shape, tail.shape))
    chk("edge_keys 是整数 dtype（离散身份）", np.issubdtype(e.dtype, np.integer), str(e.dtype))
    chk("edge_valid 是整数 dtype（0/1 掩码）", np.issubdtype(v.dtype, np.integer), str(v.dtype))
    chk("层轴长度 = 值首维", len(ax["layer"].labels) == e.shape[0], str(e.shape))
    chk("query 轴长度 = 值第二维", len(ax["query"].labels) == e.shape[1], str(e.shape))
    chk("带 k 轴（top-k 名次）", "k" in ax and len(ax["k"].labels) == 8, str(list(ax)))
    chk("带 key 轴（key 位置坐标）", "key" in ax and len(ax["key"].labels) >= 1, str(list(ax)))
    ent = np.asarray(snap_main.get("attnflow.entropy_layer").value)
    chk("逐层熵长度 = 层数", ent.shape[0] == n_layers, str(ent.shape))
    chk("逐层熵有限且非负（nats）",
        bool(np.isfinite(ent).all()) and bool((ent >= 0).all()), str(ent))
    n_exp = int(((batch.target_ids[0, 1:] >= 0) & batch.positions[0, 1:]).sum())
    chk("query 数 = 被评测位置数（独立数一遍）", n_q == n_exp, "%d vs %d" % (n_q, n_exp))

    print()
    print("=" * 90)
    print("T21 数值（权重范围 / 因果性 / key 合法 / 截断质量）")
    print("=" * 90)
    W = ew                                  # 逐条边的权重 [层, query, k]
    K = e                                   # key 绝对位置 [层, query, k]（整数）
    V = v                                   # 观测掩码 [层, query, k]
    MASS = mass                             # 捕获质量 [层, query]
    TAIL = tail                             # 被截掉的质量 [层, query]
    wv = W[V > 0]
    chk("权重 ∈ [0,1]（只看观测到的名次）",
        bool((wv >= -1e-9).all() and (wv <= 1 + 1e-9).all()),
        "min=%.3g max=%.3g" % (float(wv.min()), float(wv.max())))
    chk("每个 query 的边权和 ≤ 1", bool((np.where(V > 0, W, 0.0).sum(axis=-1) <= 1 + 1e-6).all()),
        "max=%.6f" % float(np.where(V > 0, W, 0.0).sum(axis=-1).max()))
    chk("捕获质量 = 观测到的权重之和", np.allclose(MASS, np.where(V > 0, W, 0.0).sum(-1), atol=1e-12),
        "maxdiff=%.3g" % float(np.max(np.abs(MASS - np.where(V > 0, W, 0.0).sum(-1)))))
    chk("tail_mass = 1 − 捕获质量（截断质量单独记）",
        np.allclose(TAIL, 1.0 - MASS, atol=1e-12) and bool((TAIL >= -1e-6).all()),
        "min=%.3g" % float(TAIL.min()))
    qpos = np.asarray([int(lbl.split(":p")[1]) for lbl in ax["query"].labels])
    K2 = K.reshape(n_layers * n_q, 8)          # 层主序展平
    Kf = K2.reshape(-1)
    Qf = np.repeat(np.tile(qpos, n_layers), 8)    # 层主序，每行的 8 个 key 共用同一 query
    valid = Kf >= 0
    chk("key 位置全是整数（无非整数编号）", bool((Kf == np.round(Kf)).all()),
        "n_nonint=%d" % int((Kf != np.round(Kf)).sum()))
    chk("key 位置 ∈ [0, T)", bool((Kf[valid] >= 0).all() and (Kf[valid] < batch.T).all()),
        "max=%g" % float(Kf[valid].max()))
    chk("key 位置 ≤ query 位置（因果）", bool((Kf[valid] <= Qf[valid]).all()),
        "viol=%d" % int((Kf[valid] > Qf[valid]).sum()))
    chk("同一 query 的 key 不重复", all(len(set(K2[i][K2[i] >= 0].tolist())) ==
                                        int((K2[i] >= 0).sum()) for i in range(min(20, K2.shape[0]))))
    chk("valid 掩码 = (key ≥ 0)",
        bool(np.array_equal(V, (K >= 0).astype(K.dtype))), "")
    chk("权重按名次递减（top-k 有序）",
        bool(np.all(np.diff(np.where(V > 0, W, -1.0), axis=-1) <= 1e-6)), str(W[0, :3]))

    print()
    print("=" * 90)
    print("T22 口径独立复算（手写 causal softmax + 头均值 top-k）")
    print("=" * 90)
    layers, qidx, ents = ref_flow(d, batch, topk=8)
    chk("独立复算的 query 位置数 = 探针的 query 数", len(qidx) == n_q,
        "%d vs %d" % (len(qidx), n_q))
    ok_idx, ok_val, ok_ent = True, True, True
    for li in range(min(len(layers), n_layers)):
        ridx, rval = layers[li]
        ok_idx = ok_idx and np.array_equal(ridx.astype(np.int64), K[li])
        ok_val = ok_val and np.allclose(rval, W[li], atol=1e-6)
        ok_ent = ok_ent and abs(ents[li] - float(ent[li])) < 1e-6
    chk("key 位置逐位 ≡ 独立复算", ok_idx, str(layers[0][0][:2]))
    chk("权重 ≡ 独立复算（1e-6）", ok_val, "got=%s ref=%s" % (W[0, :3], layers[0][1][0, :3]))
    chk("逐层熵 ≡ 独立复算（1e-6）", ok_ent, "%s vs %s" % (ent, ents))
    print()
    print("=" * 90)
    print("T23 没有数据就不出数（不出 bundle、不出假值）")
    print("=" * 90)
    # (a) manifest 里没有 attention-like 角色 ⇒ 探针不可用
    man_a = declare(d, name="dense")
    man_a["roles"].pop("attention-like", None)
    _, snap_a, bl_a = run_probe(d, batch, "snap_norole", manifest=man_a)
    chk("缺角色 ⇒ 不出任何 bundle", len(bl_a) == 0 and not snap_a.has("attnflow.edge_keys"),
        str([b.key for b in bl_a]))
    chk("缺角色 ⇒ available() 为假",
        not AttnFlowProbe().available(man_a), "")
    # (b) 角色指向不存在的模块 ⇒ 规格推不出 ⇒ 不出数
    man_b = declare(d, name="dense")
    man_b["roles"]["attention-like"] = ["model.layers.99.self_attn"]
    _, snap_b, bl_b = run_probe(d, batch, "snap_badmod", manifest=man_b)
    chk("模块不存在 ⇒ 不出任何 bundle", len(bl_b) == 0 and not snap_b.has("attnflow.edge_keys"),
        str([b.key for b in bl_b]))
    # (c) 没有被评测位置 ⇒ 不出数（而不是出一堆 NaN）
    nb = make_batch()
    nb.positions = torch.zeros_like(nb.positions)
    _, snap_c, bl_c = run_probe(d, nb, "snap_nopos")
    chk("无被评测位置 ⇒ 不出任何 bundle", len(bl_c) == 0 and not snap_c.has("attnflow.edge_keys"),
        str([b.key for b in bl_c]))
    # (d) 角色指向非注意力模块 ⇒ 规格推不出 ⇒ 不出数
    man_d = declare(d, name="dense")
    man_d["roles"]["attention-like"] = ["model.norm"]
    _, snap_notattn, bl_d = run_probe(d, batch, "snap_notattn", manifest=man_d)
    chk("非注意力模块 ⇒ 不出任何 bundle", len(bl_d) == 0, str([b.key for b in bl_d]))

    print()
    print("=" * 90)
    print("T24 确定性（两次跑逐位一致）")
    print("=" * 90)
    _, snap_main2, _ = run_probe(d, batch, "snap_dense")
    same = all(np.array_equal(np.asarray(snap_main.get(k).value), np.asarray(snap_main2.get(k).value))
               for k in snap_main.keys())
    chk("两次产出同款 bundle", set(snap_main.keys()) == set(snap_main2.keys()),
        str(set(snap_main.keys()) ^ set(snap_main2.keys())))
    chk("逐 bundle 数值完全一致", same, "")
    chk("content_hash 一致", snap_main.content_hash() == snap_main2.content_hash())

    print()
    print("=" * 90)
    print("T25 top-k 可配 + 口径/溯源齐全")
    print("=" * 90)
    _, snap_k4, _ = run_probe(d, batch, "snap_k4", topk=4)
    e4 = np.asarray(snap_k4.get("attnflow.edge_keys").value)
    chk("k=4 ⇒ 数组宽度 4", e4.shape[2] == 4, str(e4.shape))
    chk("k=4 时 k 轴长 4", len(snap_k4.get("attnflow.edge_keys").axes["k"].labels) == 4, "")
    chk("bundle 带口径（估计器/行集）",
        all(b.caliber.estimator != "?" and b.caliber.rowset != "?" for b in bundles))
    chk("bundle 带溯源（脚本/快照）",
        all(b.provenance.script == "tests" and b.provenance.snapshot_id == "snap_dense"
            for b in bundles))
    chk("全部 bundle 通过 Bundle.validate",
        all(not b.validate() for b in bundles),
        str([(b.key, b.validate()) for b in bundles if b.validate()]))
    chk("口径写明 top-k 与逐样本留存",
        "top8" in snap_main.get("attnflow.edge_keys").caliber.aggregation
        and snap_main.get("attnflow.edge_keys").caliber.aggregation.startswith("per_sample"),
        snap_main.get("attnflow.edge_keys").caliber.aggregation)
    chk("快照可存可取", set(Snapshot.load(snap_main.root).keys()) == set(snap_main.keys()))

    print()
    print("=" * 90)
    print("T26 架构无关：MoE 玩具模型同样跑得出（代码未改）")
    print("=" * 90)
    mo = moe_toy()
    _, snap_m, bl_m = run_probe(mo, batch, "snap_moe")
    chk("MoE 出 attnflow.edge_keys", snap_m.has("attnflow.edge_keys"))
    chk("MoE 出 attnflow.entropy_layer", snap_m.has("attnflow.entropy_layer"))
    em = np.asarray(snap_m.get("attnflow.edge_mass").value)
    chk("MoE 捕获质量 ∈ [0,1]",
        bool((em >= -1e-9).all() and (em <= 1 + 1e-6).all()), str(em.max()))
    src = open(os.path.join(PKG_PARENT, "atlas_runtime", "probes", "attn_flow.py"),
               encoding="utf-8").read()
    banned = ["bonsai", "qwen", "Qwen3", "gdn", "linear_attn", "self_attn",
              "down_proj", "up_proj", "gate_proj"]
    hit = [b for b in banned if b in src]
    chk("attn_flow.py 无模型专属记号", not hit, str(hit))

    print()
    print("=" * 90)
    print("T27 三类字段分离（离散身份 / 连续量 / 元数据；口径显式）")
    print("=" * 90)
    by_key = {b.key: b for b in bundles}
    for k in RECORD_KEYS:
        b = by_key[k]
        chk("%s 显式声明逐样本口径（aggregation_scope=per_sample）" % k,
            b.meta.get("aggregation_scope") == "per_sample"
            and b.caliber.aggregation.startswith("per_sample"),
            "%s / %s" % (b.meta.get("aggregation_scope"), b.caliber.aggregation))
        chk("%s 带 field_class" % k, bool(b.meta.get("field_class")), str(b.meta.get("field_class")))
        chk("%s 带 sample_id（样本身份）" % k, bool(b.meta.get("sample_id")),
            str(b.meta.get("sample_id")))
    chk("离散身份 bundle（edge_keys/edge_valid）是整数 dtype",
        all(np.issubdtype(np.asarray(by_key[k].value).dtype, np.integer)
            for k in ("attnflow.edge_keys", "attnflow.edge_valid")), "")
    chk("连续量 bundle（weights/mass/tail_mass）是浮点 dtype",
        all(not np.issubdtype(np.asarray(by_key[k].value).dtype, np.integer)
            for k in ("attnflow.edge_weights", "attnflow.edge_mass", "attnflow.tail_mass")), "")
    chk("熵 bundle 不是逐样本记录（可跨行平均）",
        by_key["attnflow.entropy_layer"].meta.get("aggregation_scope") is None
        and by_key["attnflow.entropy_layer"].caliber.aggregation.startswith("mean_over"),
        by_key["attnflow.entropy_layer"].caliber.aggregation)
    chk("元数据带 position_frame / seq_len / n_query_positions / topk",
        all(by_key["attnflow.edge_keys"].meta.get(f) is not None
            for f in ("position_frame", "seq_len", "n_query_positions", "topk")), "")
    chk("元数据带 batch_index（query_rows）与 query_position（query_positions）",
        len(by_key["attnflow.edge_keys"].meta.get("query_rows") or []) == n_q
        and len(by_key["attnflow.edge_keys"].meta.get("query_positions") or []) == n_q, "")

    print()
    print("=" * 90)
    print("T28 top-k 截断：未观测名次不是零概率；被截掉的质量单独记")
    print("=" * 90)
    # (a) topk > T ⇒ 名次补位：该名次未被观测 ⇒ key=-1 / valid=0 / weight=NaN
    small = make_batch(T=6, per=6, n_seg=1)
    _, snap_s, bl_s = run_probe(d, small, "snap_small", topk=8)
    ks = np.asarray(snap_s.get("attnflow.edge_keys").value)
    ws = np.asarray(snap_s.get("attnflow.edge_weights").value)
    vs = np.asarray(snap_s.get("attnflow.edge_valid").value)
    ts = np.asarray(snap_s.get("attnflow.tail_mass").value)
    ms = np.asarray(snap_s.get("attnflow.edge_mass").value)
    chk("T=6 < topk=8 ⇒ 数组仍是宽度 8（不截断形状）", ks.shape[2] == 8, str(ks.shape))
    chk("未观测名次 key = -1", bool((ks[:, :, 6:] == -1).all()), str(ks[0, 0]))
    chk("未观测名次 valid = 0", bool((vs[:, :, 6:] == 0).all()), str(vs[0, 0]))
    chk("未观测名次 weight = NaN（不是 0.0 ⇒ 未观测 ≠ 零概率）",
        bool(np.isnan(ws[:, :, 6:]).all()) and not bool((ws[:, :, 6:] == 0.0).any()),
        str(ws[0, 0]))
    chk("观测到的名次 weight 有限", bool(np.isfinite(ws[:, :, :6]).all()), str(ws[0, 0]))
    chk("topk ≥ T 时全部 key 都被观测 ⇒ 捕获质量 ≈ 1、tail ≈ 0",
        bool(((ms >= 1 - 1e-5) & (ms <= 1 + 1e-5)).all())
        and np.allclose(ts, 1.0 - ms, atol=1e-12) and bool((ts >= -1e-6).all()),
        "mass∈[%.6f,%.6f] tail∈[%.3g,%.3g]" % (ms.min(), ms.max(), ts.min(), ts.max()))
    # (b) topk < T ⇒ 真的截断：捕获质量 < 1，被截掉的质量进 tail_mass
    _, snap_t, _ = run_probe(d, small, "snap_small_k2", topk=2)
    kt = np.asarray(snap_t.get("attnflow.edge_keys").value)
    wt = np.asarray(snap_t.get("attnflow.edge_weights").value)
    vt = np.asarray(snap_t.get("attnflow.edge_valid").value)
    tt = np.asarray(snap_t.get("attnflow.tail_mass").value)
    mt = np.asarray(snap_t.get("attnflow.edge_mass").value)
    chk("topk=2 < T=6 ⇒ 所有名次都被观测（没有 -1 补位）",
        bool((kt >= 0).all()) and bool((vt > 0).all()), str(kt[0, 0]))
    chk("topk < T ⇒ 捕获质量 ≤ 1（不超）", bool((mt <= 1 + 1e-6).all()),
        "max=%.6f" % float(mt.max()))
    chk("被截掉的质量 = 1 − 捕获质量，且 ≥ 0（浮点容差 1e-6）",
        np.allclose(tt, 1.0 - mt, atol=1e-12) and bool((tt >= -1e-6).all()),
        "tail∈[%.3g,%.3g]" % (float(tt.min()), float(tt.max())))
    chk("确有 query 被 top-k 截断（tail > 0，截断质量看得见）",
        bool((tt > 1e-6).any()), "max_tail=%.3g" % float(tt.max()))
    chk("截断时权重仍是 softmax 概率（≤ 1、行和 ≤ 1）",
        bool((wt <= 1 + 1e-9).all()) and bool((wt.sum(-1) <= 1 + 1e-6).all()),
        "max=%.6f" % float(wt.sum(-1).max()))

    print()
    print("=" * 90)
    print("T29 合批回归：两条不同输入经通用聚合器后 key 仍是原始整数")
    print("=" * 90)
    man = declare(d, name="dense")

    def two_row_batch(sid, ids):
        t = torch.tensor([ids], dtype=torch.long)
        return Batch(sample_id=sid, input_ids=t, target_ids=torch.roll(t, -1, dims=1),
                     seg_ids=None, seg_names=[], positions=torch.ones_like(t, dtype=torch.bool),
                     extra={"rowset": "synth", "scope": "n/a", "attnflow_topk": 8})

    rows = [{"id": "rowA", "ids": [1, 2, 3, 4, 5, 6]},
            {"id": "rowB", "ids": [7, 8, 9, 10, 11, 12]}]

    def one(row):
        ctx = ProbeContext(d, man, two_row_batch(row["id"], row["ids"]), device="cpu",
                           snapshot_id="snap_batch", script="tests", model_hash="")
        reg = ProbeRegistry()
        reg.register(AttnFlowProbe())
        return reg.run(ctx)

    single = {}
    for row in rows:
        agg1 = Aggregator()
        run_rows([row], one, agg=agg1, device="cpu")
        single[row["id"]] = {b.key: np.asarray(b.value) for b in agg1.finalize()}
    agg2 = Aggregator()
    res2 = run_rows(rows, one, agg=agg2, device="cpu")
    merged = {b.key: b for b in agg2.finalize()}
    chk("两行都跑成", res2.rows_used == 2 and not res2.errors, str(res2.errors))
    ok_rec = True
    for sid in ("rowA", "rowB"):
        for k in RECORD_KEYS:
            key = "%s@%s" % (k, sid)
            if key not in merged:
                ok_rec = False
                chk("留存 %s" % key, False, "缺失")
                continue
            got, ref = np.asarray(merged[key].value), single[sid]["%s@%s" % (k, sid)]
            same = (np.array_equal(got, ref) if got.dtype.kind != "f"
                    else np.array_equal(got, ref, equal_nan=True))
            if not same:
                ok_rec = False
                chk("%s 与单行运行逐位一致" % key, False, "不一致")
    chk("每条边记录与单行运行逐位一致（离散身份没被平均）", ok_rec, "")
    keys_all = np.concatenate([np.asarray(merged["attnflow.edge_keys@%s" % s].value).reshape(-1)
                               for s in ("rowA", "rowB")])
    chk("合批后不存在任何非整数 key 编号",
        bool((keys_all == np.round(keys_all)).all()),
        "n_nonint=%d/%d" % (int((keys_all != np.round(keys_all)).sum()), keys_all.size))
    chk("合批后 key 仍是 int64 dtype",
        all(np.asarray(merged["attnflow.edge_keys@%s" % s].value).dtype == np.int64
            for s in ("rowA", "rowB")), "")
    chk("跨样本留存口径显式（per_sample + n_samples）",
        all(str(merged["attnflow.edge_keys@%s" % s].caliber.aggregation).startswith("per_sample")
            and merged["attnflow.edge_keys@%s" % s].caliber.extra.get("n_samples") == 2
            for s in ("rowA", "rowB")),
        str(merged["attnflow.edge_keys@rowA"].caliber.aggregation))
    chk("熵 bundle 仍在合批输出里（可跨行平均的量不受影响）",
        "attnflow.entropy_layer" in merged and "attnflow.entropy" in merged,
        str(sorted(merged)))
    agg3 = Aggregator()
    dup = [{"id": "rowA", "ids": [1, 2, 3, 4, 5, 6]}, {"id": "rowA", "ids": [7, 8, 9, 10, 11, 12]}]
    res3 = run_rows(dup, one, agg=agg3, device="cpu")
    chk("同一 (key, 样本) 加两次 ⇒ 报错（不覆盖、不平均）",
        any("身份冲突" in str(e.get("error") or "") for e in res3.errors),
        str([e.get("error") for e in res3.errors])[:120])

    print()
    print("=" * 90)
    if FAILED:
        print("RESULT: FAIL %d -> %s" % (len(FAILED), FAILED))
        return 1
    print("RESULT: ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
