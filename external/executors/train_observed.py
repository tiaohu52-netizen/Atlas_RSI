#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""train_observed.py -- **外部训练执行器**：训练过程本身被观测

迁移动作：本文件原为 ``atlas_runtime/commands/train_observed.py``。设计 §3.2 PY-3
规定 Atlas 的 Python 包内不执行训练（``optimizer.step()`` / ``loss.backward()`` /
``clip_grad_norm_`` 都不许出现），训练循环属于**外部执行器**，Atlas 只保留可挂入外部
循环的**观测节点**（``atlas_runtime/nodes/`` 的 hooks 与 ``TrainingSession``——本文件
仍在用它们，那是合法形态）。因此它现在住在 ``external/executors/``：
**不是 Atlas 核心、不被 ``atlas_runtime`` 导入、不作为包安装**（见同目录 README.md）。

**为什么这里可以有 ``argparse`` 与 ``main()``**：PY-8 的单一进程入口禁令约束 Atlas 的
Python 模块；本执行器按定义在 Atlas 之外，入口是给执行人用的。

核心主张（不变，但**立场换了主人**：停机/早停是执行器自己的策略；Atlas 侧的裁定
只能由 Rust 以 ``authority = proposal`` 给出，见 ATLAS.md §1「执行的地位」）：
  * **训练中被观测的不只是 loss**：每隔 K 步，就在留出集上按**声明 v3 的观测计划**
    跑一遍**通用执行器** ⇒ 得到**多量学习曲线**（hit / nll / 熵 / 逐层有效秩 / 逐层 rms …）
  * **什么时候停，由模型自己回答**：停机判据是**模型自己的读数**
    （留出主量连续不降 ⇒ 停；或守护量塌到基线以下 ⇒ 停：「学会了但塌了」）
  * **学到了什么、失去了什么**：训练前 / 训练后跑**同一份观测计划**、逐量对比
    ⇒ 得失表（哪些量涨了、哪些塌了、哪些没动）
  * **超参不由人手定**：超参是假设空间的一维，由读数驱动选择（探索侧负责编排）

为什么必须是"模型自己回答"：训练目标（loss 下降）只说明**训练集**被拟合了；
**泛化**与**能力得失**只有模型自己的留出读数能说。外部拍一个 steps/epoch，
量到的是"我调了多少"，不是"模型学到了什么"。

用法：
  python3 -u external/executors/train_observed.py \
      --model hf:/path/to/base --corpus corpus_xxx_chapters.json \
      --steps 600 --eval-every 25 --out work/train/observed
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# 仓库根由这个文件自己的位置决定（不写死某台机器的绝对路径）
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from atlas_runtime import measure                                   # noqa: E402
from atlas_runtime import decl_v3                                  # noqa: E402
from atlas_runtime.contract import (Bundle, Caliber, Provenance,    # noqa: E402
                                    Snapshot)
from atlas_runtime.declaration import declare                      # noqa: E402

SCRIPT = "external/executors/train_observed.py"

# **守护量**：这些量塌了 ⇒ 即使主量在降也要停（「学会了但塌了」）
GUARD_QUANTITIES = ("repr.effective_rank@attention-like", "repr.effective_rank@mlp-like")
# **主量**：留出集上要变好的量（停机判据看它）
PRIMARY_QUANTITY = "readout.nll@lm_head"


def load_chapters(path: str, tok, max_chapters: int, min_len: int) -> List[List[int]]:
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    chapters = data.get("chapters") if isinstance(data, dict) else data
    out = []
    for ch in chapters[:max_chapters]:
        if not isinstance(ch, str):
            continue
        ids = tok(ch, add_special_tokens=False)["input_ids"]
        if len(ids) >= min_len:
            out.append(ids)
    return out


def make_plan(declaration_path: str) -> Dict[str, Any]:
    """调 Rust 的 ``atlas selfmeasure plan`` 出观测计划（Rust 是这条链的单一作者）。

    声明以**文件**交给 --declaration（selfmeasure plan 的入参是文件路径）。
    """
    import subprocess
    if not os.path.isfile(declaration_path):
        raise RuntimeError("声明文件不存在：%s（selfmeasure plan 的 --declaration 要一个已落盘的声明文件）"
                           % declaration_path)
    for candidate in (os.path.join(ROOT, "target", "release", "atlas"),
                      os.path.join(ROOT, "target", "debug", "atlas")):
        if os.path.exists(candidate):
            proc = subprocess.run([candidate, "selfmeasure", "plan",
                                   "--declaration", declaration_path],
                                  capture_output=True, text=True)
            if proc.returncode != 0:
                raise RuntimeError("atlas selfmeasure plan 失败（退出码 %d）：%s"
                                   % (proc.returncode, (proc.stderr or "")[:300]))
            return json.loads(proc.stdout)
    raise RuntimeError("找不到 atlas 二进制（先 cargo build -p atlas-cli）")


def observe(model, chapters: List[List[int]], plan_items, device: str) -> Dict[str, float]:
    """在留出集上按计划取量 ⇒ 逐量聚合（**模型自己的读数**）。"""
    import torch
    acc: Dict[str, List[float]] = {}
    for ids in chapters:
        ids_t = torch.tensor([ids], device=device)
        vals, _miss = measure.run_plan(model, ids_t, plan_items)
        for qty, per_path in vals.items():
            for pid, v in per_path.items():
                acc.setdefault("%s@%s" % (qty, role_of.get(pid, "?")), []).append(float(v))
    return {k: float(np.mean(v)) for k, v in acc.items() if v}


def select_items(plan_items, keep: Optional[set]) -> List[Dict[str, Any]]:
    """从计划里挑**观测用的少量量**。

    为什么不全跑：一次观测 = 留出章数 × 计划项数 次前向；全量（149 项 × 16 章）
    慢到没法用。**观测要的是趋势与护栏，不是全量复算** ⇒ 取代表量即可。
    """
    if not keep:
        return list(plan_items)
    out = []
    for item in plan_items:
        qty = item.get("quantity", "")
        pid = item.get("pathway_id") or ""
        role = role_of.get(pid, "?")
        key = "%s@%s" % (qty, role)
        if key in keep:
            out.append(item)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="底座（hf:<path>）")
    ap.add_argument("--corpus", required=True, help="章级文本 json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=600, help="**上限**（不是目标：真停机由模型自己判）")
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--patience", type=int, default=3, help="留出主量连续不降几次就停")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=int, default=16)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--train-chapters", type=int, default=400)
    ap.add_argument("--holdout-chapters", type=int, default=16)
    ap.add_argument("--guard-ratio", type=float, default=0.5,
                    help="守护量掉到基线的这个比例以下就停")
    ap.add_argument("--observe-quantities", default="readout.nll@lm_head,readout.hit@lm_head,readout.logit_entropy@lm_head,repr.effective_rank@attention-like,repr.effective_rank@mlp-like,repr.rms_norm@attention-like", help="观测用的代表量（逗号分隔）")
    ap.add_argument("--node-plan", default=None,
                    help="Atlas 节点计划；给训练 forward/backward/step 追加在线内部观测")
    ap.add_argument("--node-observe-out", default=None,
                    help="Atlas 节点观测 NDJSON 输出文件")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)

    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # 位置由注册表判定（谁认领这条 spec、它指向哪里）；本命令不再自己拆前缀。
    # 装载仍走 transformers：这条链要在同一个模块树上做 peft 注入与在线观测。
    from atlas_runtime import adapters as AD
    path = AD.adapter_for(a.model).require().location
    tok = AutoTokenizer.from_pretrained(path)
    chapters = load_chapters(a.corpus, tok, a.train_chapters + a.holdout_chapters,
                             min(64, a.seq_len))
    holdout = chapters[-a.holdout_chapters:] if a.holdout_chapters else []
    train = chapters[:-a.holdout_chapters] if a.holdout_chapters else chapters
    print("[data] 训练 %d 章 / 留出 %d 章" % (len(train), len(holdout)), flush=True)

    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).to(a.device)
    manifest = declare(model, name="train-observed")
    declaration = decl_v3.to_v3(manifest, model_spec=a.model)
    with open(os.path.join(a.out, "declaration_v3.json"), "w", encoding="utf-8") as fh:
        json.dump(declaration, fh, ensure_ascii=False, indent=1)
    plan = make_plan(os.path.join(a.out, "declaration_v3.json"))
    plan_items = plan.get("items") or []
    print("[plan] %d 项观测计划" % plan.get("n_items", 0), flush=True)

    global role_of
    role_of = {p.get("id"): p.get("role", "?") for p in declaration.get("pathways") or []}

    # 观测用**代表量集合**（全量太慢）：主量 + 守护量 + 每角色一个有效秩
    observe_items = select_items(plan_items, set(a.observe_quantities.split(",")))
    print("[plan] 观测取 %d 项（代表量）：%s"
          % (len(observe_items), ", ".join(a.observe_quantities.split(","))), flush=True)

    # ---- 训练前的读数（基线）----
    base_obs = observe(model, holdout, observe_items, a.device)
    print("[obs] 训练前：%s" % json.dumps(
        {k: round(v, 4) for k, v in sorted(base_obs.items())}, ensure_ascii=False), flush=True)

    # ---- LoRA 注入（按角色挑目标，不认架构名）----
    roles = manifest.get("roles") or {}
    mods = dict(model.named_modules())
    targets: List[str] = []
    for role in ("attention-like", "mlp-like"):
        for nm in roles.get(role, []) or []:
            mod = mods.get(nm)
            if mod is None:
                continue
            for sub, child in mod.named_modules():
                if sub and isinstance(child, torch.nn.Linear):
                    full = "%s.%s" % (nm, sub)
                    if full not in targets:
                        targets.append(full)
    cfg = LoraConfig(r=a.rank, lora_alpha=a.alpha, lora_dropout=0.0, bias="none",
                     task_type="CAUSAL_LM", target_modules=targets)
    peft_model = get_peft_model(model, cfg)
    opt = torch.optim.AdamW([p for p in peft_model.parameters() if p.requires_grad], lr=a.lr)

    # ---- 训练批次 ----
    rng = np.random.RandomState(0)
    chunks: List[List[int]] = []
    for ch in train:
        for i in range(0, len(ch) - a.seq_len, a.seq_len):
            chunks.append(ch[i:i + a.seq_len])
    order = rng.permutation(len(chunks)) if chunks else []

    curve: List[Dict[str, Any]] = []
    if a.node_plan:
        from atlas_runtime.nodes import TrainingSession, load_plan
        if a.node_observe_out:
            node_fh = open(a.node_observe_out, "a", encoding="utf-8")
            def emit_node_event(event):
                payload = event.__dict__ if hasattr(event, "__dict__") else event
                node_fh.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")
                node_fh.flush()
        else:
            node_fh = None
            emit_node_event = None
        node_session = TrainingSession(peft_model, specs=load_plan(a.node_plan),
                                       manifest=manifest, callback=emit_node_event)
        node_session.__enter__()
    else:
        node_fh = None
        node_session = None
    base_guard = {q: base_obs.get(q) for q in GUARD_QUANTITIES}
    best_primary = float("inf")
    patience = 0
    stop_reason = "达到步数上限"
    step = 0
    t_train = time.time()
    while step < a.steps:
        for ci in order:
            if step >= a.steps:
                break
            ids = torch.tensor([chunks[ci] for _ in range(a.batch)], device=a.device)
            if node_session:
                node_session.before_forward(ids)
            out = peft_model(input_ids=ids, labels=ids)
            if node_session:
                node_session.after_forward(out)
            out.loss.backward()
            if node_session:
                node_session.after_backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in peft_model.parameters() if p.requires_grad], 1.0)
            opt.step()
            if node_session:
                node_session.after_step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % a.eval_every != 0 and step != a.steps:
                continue
            peft_model.eval()
            obs = observe(model, holdout, observe_items, a.device)
            peft_model.train()
            primary = obs.get(PRIMARY_QUANTITY)
            row = {"step": step, "train_loss": float(out.loss.item()),
                   "primary": primary, "obs": obs}
            curve.append(row)
            print("[obs] step %d loss=%.4f %s=%.4f | %s"
                  % (step, float(out.loss.item()), PRIMARY_QUANTITY, primary or float("nan"),
                     json.dumps({k: round(v, 4) for k, v in sorted(obs.items())},
                                ensure_ascii=False)), flush=True)
            # ---- 停机判据：**模型自己的读数** ----
            collapsed = None
            for q in GUARD_QUANTITIES:
                b = base_guard.get(q)
                cur = obs.get(q)
                if b and cur and cur < b * a.guard_ratio:
                    collapsed = "%s 塌到基线的 %.0f%%（%.4f < %.4f）" % (q, 100 * a.guard_ratio, cur, b)
                    break
            if collapsed:
                stop_reason = "守护量塌陷：%s" % collapsed
                step = a.steps
                break
            if primary is not None:
                if primary < best_primary - 1e-4:
                    best_primary = primary
                    patience = 0
                else:
                    patience += 1
                    if patience >= a.patience:
                        stop_reason = ("留出 %s 连续 %d 次不再下降（最好 %.4f）"
                                       % (PRIMARY_QUANTITY, patience, best_primary))
                        step = a.steps
                        break
    final_obs = curve[-1]["obs"] if curve else base_obs
    if node_session:
        node_session.close()
    if node_fh:
        node_fh.close()

    # ---- 得失表：训练前 vs 训练后，**同一份观测计划**逐量对比 ----
    gains: Dict[str, Dict[str, float]] = {}
    for q, v in sorted(final_obs.items()):
        b = base_obs.get(q)
        if b is None:
            continue
        gains[q] = {"before": b, "after": v, "delta": v - b,
                    "rel": (v - b) / abs(b) if b else float("nan")}
    print("[gains] 训练前 vs 训练后（同一份观测计划）:", flush=True)
    for q, g in gains.items():
        print("   %-42s %+.4f (%.4f → %.4f)" % (q, g["delta"], g["before"], g["after"]), flush=True)

    # ---- 落盘 ----
    cal = Caliber(estimator="atlas_runtime.commands.train_observed",
                  rowset="corpus:holdout_tail/%d" % len(holdout), n=len(holdout),
                  aggregation="mean_over_rows", scope="n/a",
                  extra={"model": a.model, "corpus": a.corpus, "lr": a.lr,
                         "rank": a.rank, "eval_every": a.eval_every,
                         "patience": a.patience, "guard_ratio": a.guard_ratio,
                         "stop_reason": stop_reason,
                         "note": "停机与得失都由模型自己的读数决定"})
    snap = Snapshot(a.out, snapshot_id="train_observed",
                    model={"name": a.model, "arm": "train_observed", "model_kind": "probe"})
    prov = Provenance(artifact=a.out, script=SCRIPT,
                      model_hash=manifest.get("weight_hash", ""), snapshot_id="train_observed")
    for q, g in gains.items():
        snap.put(Bundle(key="train.gain.%s" % q, value=g["delta"], kind="scalar",
                        unit="scalar", caliber=cal, provenance=prov,
                        meta={"meaning": "训练前后同一份观测计划下该量的变化",
                              "before": g["before"], "after": g["after"],
                              "rel": g["rel"], "primary_axis": ""}))
    for row in curve:
        snap.put(Bundle(key="train.curve.%s@step%04d" % (PRIMARY_QUANTITY, row["step"]),
                        value=float(row["primary"]), kind="scalar", unit="nll",
                        caliber=cal, provenance=prov,
                        meta={"meaning": "留出主量学习曲线（模型自己的读数）",
                              "train_loss": row["train_loss"], "primary_axis": ""}))
    with open(os.path.join(a.out, "curve.json"), "w", encoding="utf-8") as fh:
        json.dump({"curve": curve, "base_obs": base_obs, "final_obs": final_obs,
                   "gains": gains, "stop_reason": stop_reason,
                   "stopped_at_step": step,
                   "elapsed_sec": time.time() - t0}, fh, ensure_ascii=False, indent=1)
    snap.save()
    print("[done] 停机原因：%s（step %d，用时 %.1fs，%d 个 bundle）"
          % (stop_reason, step, time.time() - t0, len(snap.bundles)), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
