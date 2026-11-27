#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""run_adapt.py -- **适配度判定**：训练集 × {ngram 表, 4bit 底座, 两者联合}

回答的问题：**这份训练集，在这个模型上，用哪种机制承载最合适？**

适配度**不是一个数**，是三个（压成一个数就是替用户做取舍）：
  * **能力增量** capability：机制挂上去后，模型在留出数据上的读数变了多少
  * **承载成本** cost：机制自己要多少（表的键数/字节；量化底座的相对误差/显存）
  * **独有效应** unique：别的机制不在时它自己还剩多少（= 联合臂与单挂臂之差）

臂（每个臂 = 一次前向，挂载物在该臂内同时在位）：
  base    bf16 裸模型
  ngram   bf16 + n-gram 候选表（挂进模型自己的输出分布）
  q4      4bit NF4 底座（QLoRA 的底座那一半）
  joint   **同一次前向**里同时挂表与 4bit 底座 ⇒ 交互项真在数里

口径纪律（两条，都是"不许骗自己"）：
  1. **两种 scope 分开报**：
     - ``train``：表用全部语料建（含留出章自己的贡献）⇒ 是"训练口径"的证据
     - ``generalization``：表**排除**留出章的贡献 ⇒ 才是"这份数据泛化出去还有没有用"
     同一套臂跑两遍 ⇒ 两者之差就是"自我复读"的量。
  2. 每个数带口径：估计器 / 行集 / n / 聚合 / scope。

**本模块不是第二进程入口**（设计 §3.2 PY-8：Python 只有一个进程入口 = worker，由 ``atlas`` 调起）：
不解析 argv、没有 argparse。
这是**执行类**命令的函数形态（typed 入参 + 可调用函数）：命令行表面属于唯一的 ``atlas`` 二进制，落地形态是 worker op（``atlas`` ⇒ ``python/atlas_worker.py``）；待迁 op 清单见 ``work/ir_python_standard_20261101/retired/MANIFEST.md``。
调用形态：``main(RunAdaptArgs(...)) -> int``（int 是退出码语义：0 成功 / 非 0 明确失败）。
"""
from __future__ import annotations
from .. import data_tables

import json
import os
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple


from atlas_runtime import paths as _paths      # 机器相关路径的唯一解析处
from atlas_runtime.device import resolve_device

ROOT = str(_paths.project_root())
sys.path.insert(0, ROOT)

from atlas_runtime import ir_eval                                  # noqa: E402
from atlas_runtime import quant as AQ                                   # noqa: E402
from atlas_runtime.contract import (Bundle, Caliber, Provenance,        # noqa: E402
                                    Snapshot)
from atlas_runtime.declaration import declare                          # noqa: E402
from atlas_runtime.ngram_table import NgramTable                       # noqa: E402
from atlas_runtime.slots import (NGramGuidanceSlot, QuantizedBaseSlot,  # noqa: E402
                                 SlotSpec)

SCRIPT = "atlas_runtime/commands/run_adapt.py"
ARMS = data_tables.ref("protocol_tables", "run_adapt.arms", kind="tuple")


# --------------------------------------------------------------------- 工具
def load_model(spec: str, device=None):
    """载模型 + tokenizer：**spec 归谁由注册表判定**（本命令不再拆前缀）。

    模型由认领它的适配器装载，精度用该适配器自己声明的 `load_kwargs`；
    tokenizer 只来自该适配器给出的行来源位置 —— 没有就是没有（调用方明确失败，不猜路径）。
    """
    from atlas_runtime import adapters as AD
    res = AD.adapter_for(spec).require()
    adapter = res.adapter
    device = resolve_device(device)
    loaded = adapter.load(res.spec, device=device, **adapter.load_kwargs(device))
    tok = None
    src = adapter.row_source_for(res.scheme, res.location)
    if src is not None and src.tokenizer_path:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(src.tokenizer_path)
    return loaded.model, tok


def build_table(rows: List[List[int]], n: int, scope: str, out_path: str,
                exclude: Optional[set] = None) -> NgramTable:
    """按口径建表。``generalization`` 口径排除留出章的贡献。"""
    use = rows if not exclude else [r for i, r in enumerate(rows) if i not in exclude]
    table = NgramTable.build(use, n=n, meta={"scope": scope, "n_rows_used": len(use)})
    table.save(out_path)
    return table


def readout(logits, ids) -> Dict[str, float]:
    """teacher-forced 逐位置 top-1 命中 / NLL / 熵。"""
    import torch
    lg = logits[:, :-1].float()
    tgt = ids[:, 1:]
    lp = torch.log_softmax(lg, dim=-1)
    top1 = lg.argmax(-1)
    hit = (top1 == tgt).float()
    nll = -lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    ent = -(lp.exp() * lp).sum(-1)
    # 命中率 / 平均 NLL / 平均熵都是 L2：交公式库 `estimator_mean`（PY-1）。
    return {"hit": ir_eval.mean_of(hit.detach().tolist(), "probability"),
            "nll": ir_eval.mean_of(nll.detach().tolist(), "nll"),
            "entropy": ir_eval.mean_of(ent.detach().tolist(), "nat")}


def interaction(base, a, b, joint) -> Dict[str, float]:
    """logit 空间的交互项（逐位置）：cos 与残差比。

    入参是**每个臂的逐行 logits 列表**（每行 [L, V] 的 float16 CPU 张量）。
    """
    import torch
    if not base or not a or not b or not joint:
        return {"cos": float("nan"), "rel_resid": float("nan")}
    cos_sum = 0.0
    res_sum = 0.0
    n = 0
    # 各章长度可能不同 ⇒ 按行配对（不 stack）
    for row_b, row_a, row_bb, row_j in zip(base, a, b, joint):
        bb = row_b.float()
        da = row_a.float() - bb
        db = row_bb.float() - bb
        dj = row_j.float() - bb
        s = da + db
        resid = dj - s
        nd = float(torch.linalg.vector_norm(dj).item())
        ns = float(torch.linalg.vector_norm(s).item())
        if nd > 1e-12 and ns > 1e-12:
            # 逐位置余弦是 L2 比值：交公式库 `ratio`（PY-1）。
            cos_sum += ir_eval.ratio_of(float((dj * s).sum().item()), nd * ns, "cosine")
        if nd > 1e-12:
            res_sum += ir_eval.ratio_of(
                float(torch.linalg.vector_norm(resid).item()), nd, "ratio")
        n += 1
    if n == 0:
        return {"cos": float("nan"), "rel_resid": float("nan")}
    return {"cos": ir_eval.ratio_of(cos_sum, n, "cosine"),
            "rel_resid": ir_eval.ratio_of(res_sum, n, "ratio")}


# --------------------------------------------------------------------- 主流程

@dataclass(frozen=True)
class RunAdaptArgs:
    """适配度判定：训练集 × {ngram 表, 4bit 底座, 联合}。"""
    model: str
    corpus: str
    out: str
    n_holdout: int
    cut: int
    ngram: int
    lam: float
    eps: float
    device: str


def main(a: RunAdaptArgs) -> int:

    import numpy as np
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    import torch

    # ---- 数据侧：语料（**章级文本**）→ 用模型自己的 tokenizer 分词 → 留出章 ----
    #
    # 为什么是文本不是 token：**token 空间是模型特定的**（gpt2 50257 / qwen2 151936）
    # ⇒ 语料作为通用资产存文本；分词是模型侧的事。
    from transformers import AutoTokenizer
    from atlas_runtime import adapters as AD
    _res = AD.adapter_for(a.model).require()          # 位置由注册表给出，不在这里拆前缀
    _src = _res.adapter.row_source_for(_res.scheme, _res.location)
    if _src is None or not _src.tokenizer_path:
        print("[FAIL] 适配器 %s 没有为 spec %r 给出 tokenizer 位置 ⇒ 语料无法分词，"
              "这是缺数据，不猜路径" % (_res.adapter.name, _res.spec))
        return 2
    _tok = AutoTokenizer.from_pretrained(_src.tokenizer_path)
    with open(a.corpus, encoding="utf-8") as fh:
        _data = json.load(fh)
    _chapters = _data.get("chapters") if isinstance(_data, dict) else _data
    rows: List[List[int]] = []
    for ch in _chapters:
        if not isinstance(ch, str):
            continue
        ids = _tok(ch, add_special_tokens=False)["input_ids"]
        if len(ids) >= 8:
            rows.append(ids)
    n_hold = min(a.n_holdout, max(1, len(rows) // 5))
    holdout_idx = set(range(len(rows) - n_hold, len(rows)))   # 尾部留出
    holdout = [rows[i][:a.cut] for i in sorted(holdout_idx)]
    holdout = [r for r in holdout if len(r) >= 8]
    print("[data] 语料 %d 章（%s）；留出 %d 章（尾部），评测前 %d token"
          % (len(rows), os.path.basename(a.corpus), len(holdout), a.cut), flush=True)

    # ---- 两种口径的表 ----
    tables = {}
    for scope in ("train", "generalization"):
        p = os.path.join(a.out, "table_%s" % scope)
        excl = holdout_idx if scope == "generalization" else None
        t = build_table(rows, a.ngram, scope, p, exclude=excl)
        tables[scope] = t
        print("[table][%s] 键 %d / 对 %d / 出现 %d"
              % (scope, t.n_keys, t.n_pairs, t.n_occurrences), flush=True)

    # ---- 载模型 ----
    device = resolve_device(a.device)
    model, tok = load_model(a.model, device=device)
    manifest = declare(model, name="adapt")
    print("[load] %s 完成" % a.model, flush=True)

    results: Dict[str, Dict[str, Any]] = {}
    quant_info: Dict[str, Any] = {}

    slots: Dict[str, Any] = {}
    accs: Dict[str, Dict[str, List[float]]] = {}
    stores: Dict[str, Dict[str, List[Any]]] = {}
    for scope in ("train", "generalization"):
        slots[scope] = NGramGuidanceSlot(SlotSpec(
            key="ngram.table", kind="ngram_table", attach={"position_axis": "logits"},
            effect="forward", applies_at="inference", visible=["adapt"],
            metric={"estimator": "atlas_runtime.ngram_table.apply_guidance"},
            params={"table": os.path.join(a.out, "table_%s.npz" % scope),
                    "lam": a.lam, "eps": a.eps}))
        accs[scope] = {}
        stores[scope] = {arm: [] for arm in ARMS}

    def run_arms(scope: str, arms: Tuple[str, ...]) -> None:
        """在指定 scope 上跑指定臂。

        **臂与底座的对应是硬纪律**：
          * ``base`` / ``ngram`` ⇒ **未量化**底座
          * ``q4``  / ``joint`` ⇒ **4bit** 底座
        量化**不可逆**（摘下槽也变不回 bf16）⇒ 必须**先把两个 scope 的
        base/ngram 全部跑完，再量化，再跑 q4/joint**。
        否则后一个 scope 的 base 臂会跑在已量化的底座上
        （症状：base 与 q4 的读数逐位相同，交互项恒为 0）。
        """
        slot = slots[scope]
        acc = accs[scope]
        store = stores[scope]
        for ids in holdout:
            ids_t = torch.tensor([ids], device=device)
            for arm in arms:
                mounted = []
                if arm in ("ngram", "joint"):
                    slot.attach(model, manifest)
                    slot.set_batch(ids_t)
                    mounted.append(slot)
                try:
                    with torch.no_grad():
                        out = model(input_ids=ids_t)
                    logits = out.logits if hasattr(out, "logits") else out[0]
                    ro = readout(logits, ids_t)
                    for k, v in ro.items():
                        acc.setdefault("%s@%s" % (k, arm), []).append(v)
                    store[arm].append(logits[0].to(torch.float16).cpu())
                    st = dict(slot.stats or {})
                    if st:
                        acc.setdefault("table_hit_rate@%s" % arm, []).append(
                            float(st["n_hit"]) / max(float(st["n_positions"]), 1.0))
                        if st["n_hit"]:
                            acc.setdefault("supply@%s" % arm, []).append(
                                float(st["n_truth_in"]) / max(float(st["n_hit"]), 1.0))
                            acc.setdefault("model_in@%s" % arm, []).append(
                                float(st["n_model_in"]) / max(float(st["n_hit"]), 1.0))
                finally:
                    if mounted:
                        slot.set_batch(None)
                        slot.detach()

    # 阶段 1：未量化底座（两个 scope 的 base/ngram 都先跑完）
    for scope in ("train", "generalization"):
        run_arms(scope, ("base", "ngram"))

    # 阶段 2：量化（**不可逆** ⇒ 一次）
    qslot = QuantizedBaseSlot(SlotSpec(
        key="base.q4", kind="quantized_base", attach={"role": "all"},
        effect="forward", applies_at="inference", visible=["adapt"],
        metric={"estimator": "atlas_runtime.quant.quantize_model_"},
        params={"block": AQ.DEFAULT_BLOCK, "double_quant": AQ.DEFAULT_DOUBLE_QUANT,
                "skip_roles": AQ.DEFAULT_SKIP_ROLES}))
    qslot.attach(model, manifest)
    quant_info = dict(qslot.info or {})
    qslot.detach()
    print("[quant] 4bit 底座：%s" % json.dumps(
        quant_info.get("summary", {}), ensure_ascii=False), flush=True)

    # 阶段 3：4bit 底座上的两个臂
    for scope in ("train", "generalization"):
        run_arms(scope, ("q4", "joint"))

    # 阶段 4：交互项（joint 是同一次前向里两个干预同时在位的结果）
    results: Dict[str, Dict[str, Any]] = {}
    for scope in ("train", "generalization"):
        acc = accs[scope]
        store = stores[scope]
        inter = interaction(store["base"], store["ngram"], store["q4"], store["joint"])
        acc["interaction.hit"] = [
            acc["hit@joint"][i] - acc["hit@ngram"][i] - acc["hit@q4"][i] + acc["hit@base"][i]
            for i in range(len(acc["hit@base"]))]
        acc["interaction.cos"] = [inter["cos"]]
        acc["interaction.rel_resid"] = [inter["rel_resid"]]
        results[scope] = acc
        print("[%s] base hit=%.4f ngram hit=%.4f q4 hit=%.4f joint hit=%.4f | 交互 hit=%+.4f cos=%.4f"
              % (scope,
                 np.mean(acc["hit@base"]), np.mean(acc["hit@ngram"]),
                 np.mean(acc["hit@q4"]), np.mean(acc["hit@joint"]),
                 np.mean(acc["interaction.hit"]), inter["cos"]), flush=True)

    # ---- 出 bundle（带口径）----
    cal = Caliber(estimator="atlas_runtime.commands.run_adapt",
                  rowset="corpus:holdout_tail/%d" % len(holdout), n=len(holdout),
                  aggregation="mean_over_rows", scope="n/a",
                  extra={"model": a.model, "cut_tokens": a.cut, "ngram": a.ngram,
                         "lam": a.lam, "eps": a.eps,
                         "arms": list(ARMS),
                         "note": "同一批留出章；train/generalization 只差「表是否含留出章」"})
    snap = Snapshot(a.out, snapshot_id="adapt",
                    model={"name": a.model, "arm": "adapt", "model_kind": "probe"})
    prov = Provenance(artifact=a.out, script=SCRIPT,
                      model_hash=manifest.get("weight_hash", ""), snapshot_id="adapt")

    def put(key: str, vals: List[float], unit: str, meaning: str, scope: str) -> None:
        if not vals:
            return
        arr = np.asarray([float(v) for v in vals], dtype=np.float64)
        if bool(np.all(np.isnan(arr))):
            return
        c = Caliber(estimator=cal.estimator, rowset=cal.rowset, n=cal.n,
                    aggregation=cal.aggregation, scope=scope, extra=dict(cal.extra))
        snap.put(Bundle(key=key, value=float(np.nanmean(arr)), kind="scalar", unit=unit,
                        caliber=c, provenance=prov,
                        meta={"meaning": meaning, "primary_axis": ""}))

    for scope, acc in results.items():
        for key, vals in acc.items():
            if key.startswith("hit@"):
                put("adapt.hit@%s@%s" % (scope, key.split("@")[1]), vals, "probability",
                    "留出集上该臂的 teacher-forced top-1 命中率", scope)
            elif key.startswith("nll@"):
                put("adapt.nll@%s@%s" % (scope, key.split("@")[1]), vals, "nll",
                    "留出集上该臂的平均 NLL", scope)
            elif key.startswith("entropy@"):
                put("adapt.entropy@%s@%s" % (scope, key.split("@")[1]), vals, "nat",
                    "留出集上该臂的平均输出熵", scope)
            elif key.startswith("table_hit_rate@"):
                put("adapt.table_hit_rate@%s" % scope, vals, "probability",
                    "评测位置里 n-gram 表命中的比例", scope)
            elif key.startswith("supply@"):
                put("adapt.supply@%s" % scope, vals, "probability",
                    "命中位置里真值在候选中的比例（表的供给率）", scope)
            elif key.startswith("model_in@"):
                put("adapt.model_in@%s" % scope, vals, "probability",
                    "命中位置里模型 argmax 落在候选中的比例（模型自己愿不愿意走表给的路）", scope)
            elif key == "interaction.hit":
                put("adapt.interaction.hit@%s" % scope, vals, "probability",
                    "读数上的交互项：hit_joint − (hit_ngram + hit_q4 − hit_base)", scope)
            elif key == "interaction.cos":
                put("adapt.interaction.cos@%s" % scope, vals, "cosine",
                    "评测区 logit 空间：cos(Δ_joint, Δ_ngram+Δ_q4)", scope)
            elif key == "interaction.rel_resid":
                put("adapt.interaction.rel_resid@%s" % scope, vals, "ratio",
                    "评测区 logit 空间：‖Δ_joint − (Δ_ngram+Δ_q4)‖/‖Δ_joint‖", scope)

    # 承载成本
    for scope, t in tables.items():
        put("adapt.cost.ngram_keys@%s" % scope, [float(t.n_keys)], "count",
            "承载成本：n-gram 表的键数", scope)
        put("adapt.cost.ngram_pairs@%s" % scope, [float(t.n_pairs)], "count",
            "承载成本：n-gram 表的 (ctx,nxt) 对数", scope)
    if quant_info.get("summary"):
        put("adapt.cost.q4_rel_err_median@all", [float(quant_info["summary"].get("rel_err_median", float("nan")))],
            "ratio", "承载成本：4bit 量化的相对误差中位（底座被改动了多少）", "n/a")

    with open(os.path.join(a.out, "run_meta.json"), "w", encoding="utf-8") as fh:
        json.dump({"model": a.model, "corpus": a.corpus, "n_holdout": len(holdout),
                   "cut_tokens": a.cut, "ngram": a.ngram, "lam": a.lam, "eps": a.eps,
                   "arms": list(ARMS),
                   "tables": {s: {"keys": t.n_keys, "pairs": t.n_pairs,
                                  "digest": t.meta.get("digest", "")}
                              for s, t in tables.items()},
                   "quant": quant_info.get("summary", {}),
                   "elapsed_sec": time.time() - t0, "script": SCRIPT},
                  fh, ensure_ascii=False, indent=1)
    snap.save()
    print("[done] %d 个 bundle，用时 %.1fs" % (len(snap.bundles), time.time() - t0), flush=True)
    for k in sorted(snap.bundles):
        print("  %-46s %s" % (k, snap.bundles[k].value), flush=True)
    return 0
