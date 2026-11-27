#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""train_lora.py -- **外部 LoRA / QLoRA 训练执行器**（原 ``atlas_runtime/commands/train_lora.py``）

迁移动作：设计 §3.2 PY-3 规定 Atlas 的 Python 包内不执行训练
（不调用 ``optimizer.step()`` / ``loss.backward()`` / ``clip_grad_norm_``），
训练循环属于**外部执行器**；Atlas 提供可挂入外部循环的观测节点
（``atlas_runtime/nodes/`` 的 hooks 与 ``TrainingSession`` 是合法形态，被本循环调用）。
本文件因此住在 ``external/executors/``，**不是 Atlas 核心、不被 ``atlas_runtime`` 导入、
不作为包安装**（见同目录 README.md）。

**为什么这里可以有 ``argparse`` 与 ``main()``**：PY-8 的单一入口禁令约束的是 Atlas 的
Python 模块；本执行器按定义在 Atlas 之外，入口是给执行人用的（把它做成 ``atlas``
的子命令等于把训练器请回核心，正是 ATLAS.md §1「不接管训练、不替代训练器」要避免的形态）。

训的还是原来那一件事：**给引擎一个真实的 LoRA 挂载物**，让
「训练集 × {ngram, lora, qlora}」的三机制比较成立；不是训一个好模型。

  * ``--mode lora``  ：bf16 底座 + LoRA
  * ``--mode qlora`` ：**4bit NF4 底座**（Atlas 自己的量化器，数值等价、速度不同）+ LoRA ⇒ QLoRA

导出格式（与 ``atlas_runtime.slots.LoRAGroupSlot`` 期望的一致）见 ``lora_artifact``。

用法：
  python3 -u external/executors/train_lora.py \
      --model hf:/path/to/base --corpus /path/corpus_tokens.json \
      --mode qlora --steps 300 --out work/lora/qlora_s300
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from atlas_runtime import quant as AQ                                   # noqa: E402
from atlas_runtime.commands.corpus_inputs import (                      # noqa: E402
    build_batches, chapter_split, load_chapters, path_of)
from atlas_runtime.declaration import declare                           # noqa: E402
from lora_artifact import evaluate, export_atlas_lora                   # noqa: E402

SCRIPT = "external/executors/train_lora.py"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="train_lora（外部执行器）")
    ap.add_argument("--model", required=True, help="底座模型（hf:<path>）")
    ap.add_argument("--corpus", required=True, help="章级 token json")
    ap.add_argument("--mode", default="lora", choices=["lora", "qlora"])
    ap.add_argument("--out", required=True, help="输出目录")
    ap.add_argument("--stream", default=None,
                    help="ATLSTREAM1 token 流；给了就按流切分，跳过 --corpus 分词")
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--alpha", type=int, required=True)
    ap.add_argument("--dropout", type=float, required=True)
    ap.add_argument("--seq-len", type=int, required=True)
    ap.add_argument("--batch", type=int, required=True)
    ap.add_argument("--train-chapters", type=int, required=True)
    ap.add_argument("--holdout-chapters", type=int, required=True)
    ap.add_argument("--eval-every", type=int, required=True, help="每多少步在留出集上评一次（早停用）")
    ap.add_argument("--grad-clip", type=float, required=True,
                    help="clip_grad_norm_ 的 max_norm（执行器的超参，必须显式给）")
    ap.add_argument("--roles", default="attention-like,mlp-like",
                    help="挑目标模块用的声明角色（逗号分隔）")
    ap.add_argument("--trace-out", default=None, help="逐 step 测量写为 atlas.traj_trace/1")
    ap.add_argument("--trace-probe", default=None, help="trace 绑定的 probe；给了 --trace-out 就必填")
    ap.add_argument("--trace-live", action="store_true", help="每次 eval 后发布 --trace-out 的当前轨迹")
    ap.add_argument("--observe-plan", default=None,
                    help="Atlas 节点计划；训练 forward/backward/step 输出在线摘要")
    ap.add_argument("--observe-out", default=None, help="Atlas 训练观测 NDJSON 输出文件")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--device", required=True)
    a = ap.parse_args(argv)
    if a.trace_live and not a.trace_out:
        ap.error("--trace-live 需要 --trace-out")

    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    import torch
    import numpy as np
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # ---- 数据（章级文本 ⇒ 用模型自己的 tokenizer 分词）----
    tok = AutoTokenizer.from_pretrained(path_of(a.model))
    if a.stream:
        from atlas_runtime.prescribe_io import read_stream
        chapters, _, _ = read_stream(a.stream)
        if len(chapters) != a.train_chapters + a.holdout_chapters:
            raise SystemExit("流章数与 --train-chapters/--holdout-chapters 不一致")
    else:
        chapters = load_chapters(a.corpus, tok, a.train_chapters + a.holdout_chapters,
                                 min(64, a.seq_len))
    split = chapter_split(chapters, a.holdout_chapters)
    holdout, train = split["holdout"], split["train"]
    print("[data] 训练 %d 章 / 留出 %d 章（seq=%d）" % (len(train), len(holdout), a.seq_len),
          flush=True)

    # ---- 底座 ----
    path = path_of(a.model)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).to(a.device)
    manifest = declare(model, name="lora-train")

    quant_info: Dict[str, Any] = {}
    if a.mode == "qlora":
        print("[quant] 4bit NF4 底座（atlas 自己的量化器：数值等价、速度不同）", flush=True)
        tq = time.time()
        quant_info = AQ.quantize_model_(model, manifest, block=64, double_quant=True,
                                        skip_roles=("lm_head", "embed-like"))
        print("[quant] %s（%.1fs）" % (json.dumps(quant_info.get("summary", {}), ensure_ascii=False),
                                    time.time() - tq), flush=True)

    observe_specs: List[Any] = []
    observe_fh = None
    emit_observation = None
    if a.observe_plan:
        from atlas_runtime.nodes import load_plan, TrainingSession
        observe_specs = load_plan(a.observe_plan)
        if a.observe_out:
            observe_fh = open(a.observe_out, "a", encoding="utf-8")

            def emit_observation(event):        # noqa: F811 - 与下方分支同一职责
                payload = event.__dict__ if hasattr(event, "__dict__") else event
                observe_fh.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")
                observe_fh.flush()

    recorder = None
    if a.trace_out:
        if not a.trace_probe:
            ap.error("--trace-out 需要 --trace-probe")
        from atlas_runtime.traj_trace import TraceRecorder, measure, probe_bindings
        trace_bindings = probe_bindings(a.trace_probe)
        recorder = TraceRecorder(
            a.trace_out, trace_bindings,
            train_chapters=a.train_chapters,
            holdout_chapters=a.holdout_chapters,
            vocab_size=trace_bindings["vocab_size"],
            method="%s:%s" % ("lora", a.mode), steps=a.steps,
            eval_every=a.eval_every, seed=a.seed, rank=a.rank, lr=a.lr,
            note="full-chapter teacher-forced trajectory", live=a.trace_live)
        trace_holdout = recorder.align(holdout)
        base_measure = measure(model, trace_holdout, a.device)
        recorder.add(0, base_measure, None)
        before = {"hit": base_measure["hit"], "nll": base_measure["nll"],
                  "n_chapters": len(holdout)}
    else:
        before = evaluate(model, holdout, a.seq_len, a.device)
    print("[eval] 训练前：hit=%.4f nll=%.4f" % (before["hit"], before["nll"]), flush=True)

    # ---- LoRA 注入（按声明角色挑目标模块：只认角色与结构，不认架构名）----
    targets: List[str] = []
    mods = dict(model.named_modules())
    for role in [r for r in a.roles.split(",") if r]:
        for nm in ((manifest.get("roles") or {}).get(role) or []):
            mod = mods.get(nm)
            if mod is None:
                continue
            for sub, child in mod.named_modules():
                if sub and isinstance(child, torch.nn.Linear):
                    full = "%s.%s" % (nm, sub)
                    if full not in targets:
                        targets.append(full)
    if not targets:
        print("[fail] 声明里没找到可挂 LoRA 的线性层")
        return 2
    print("[lora] 目标模块 %d 个（按角色挑的）" % len(targets), flush=True)

    cfg = LoraConfig(r=a.rank, lora_alpha=a.alpha, lora_dropout=a.dropout,
                     bias="none", task_type="CAUSAL_LM", target_modules=targets)
    peft_model = get_peft_model(model, cfg)
    trainable = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    print("[lora] 可训参数 %d（占 %.4f%%）" % (trainable, 100.0 * trainable /
                                             sum(p.numel() for p in peft_model.parameters())), flush=True)

    batches = build_batches(train, a.seq_len, a.batch, seed=a.seed, eos_id=tok.eos_token_id)
    print("[data] %d 个 batch" % len(batches), flush=True)
    if not batches:
        print("[fail] 没有可训练的 batch")
        return 2

    opt = torch.optim.AdamW([p for p in peft_model.parameters() if p.requires_grad], lr=a.lr)
    peft_model.train()
    observation = None
    if observe_specs:
        observation = TrainingSession(peft_model, specs=observe_specs,
                                      manifest=manifest, callback=emit_observation)
        observation.__enter__()
    step = 0
    t_train = time.time()
    # **按留出集早停**：机制在这份数据上的收益必须在**留出**上量。
    # 不早停的话，高 lr 会把模型推离原分布（留出 nll 反而升）⇒
    # 那测到的是「超参没调好」，不是「数据不适配」——两者不能混。
    # 早停策略属于执行器；Atlas 侧的裁定只能由 Rust 以 proposal 形式给出。
    best = {"nll": float("inf"), "hit": float("nan"), "state": None, "step": 0}
    while step < a.steps:
        for batch in batches:
            if step >= a.steps:
                break
            ids = torch.tensor([b for b in batch], device=a.device)
            if observation:
                observation.before_forward(ids)
            out = peft_model(input_ids=ids, labels=ids)
            loss = out.loss
            if observation:
                observation.after_forward(out)
            loss.backward()
            if observation:
                observation.after_backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in peft_model.parameters() if p.requires_grad], a.grad_clip)
            opt.step()
            if observation:
                observation.after_step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 20 == 0 or step == 1:
                print("[train] step %d/%d loss=%.4f (%.2fs/step)"
                      % (step, a.steps, float(loss.item()),
                         (time.time() - t_train) / max(step, 1)), flush=True)
            if step % a.eval_every == 0 or step == a.steps:
                peft_model.eval()
                if recorder:
                    measured = measure(model, trace_holdout, a.device)
                    recorder.add(step, measured, float(loss.item()))
                    ev = {"hit": measured["hit"], "nll": measured["nll"],
                          "n_chapters": len(holdout)}
                else:
                    ev = evaluate(model, holdout, a.seq_len, a.device)
                peft_model.train()
                mark = ""
                if ev["nll"] < best["nll"]:
                    best = {"nll": ev["nll"], "hit": ev["hit"], "step": step,
                            "state": {k: v.detach().to("cpu").clone()
                                      for k, v in peft_model.state_dict().items()
                                      if ".lora_" in k}}
                    mark = "  ← 最好"
                print("[eval] step %d holdout hit=%.4f nll=%.4f（最好 nll=%.4f @step %d）%s"
                      % (step, ev["hit"], ev["nll"], best["nll"], best["step"], mark), flush=True)
    peft_model.eval()
    if observation:
        observation.close()
    if observe_fh:
        observe_fh.close()
    if recorder:
        recorder.finish(best_step=best["step"])

    # 回滚到留出集上最好的那一步（早停）
    if best.get("state"):
        missing = peft_model.load_state_dict(best["state"], strict=False)
        print("[early-stop] 回滚到 step %d（holdout nll=%.4f hit=%.4f）"
              % (best["step"], best["nll"], best["hit"]), flush=True)
        del missing

    after = evaluate(model, holdout, a.seq_len, a.device)
    print("[eval] 训练后：hit=%.4f nll=%.4f" % (after["hit"], after["nll"]), flush=True)

    # ---- 导出成 atlas 能挂的 ckpt ----
    meta = {"mode": a.mode, "rank": a.rank, "alpha": a.alpha, "lr": a.lr,
            "steps": a.steps, "step": a.steps, "seq_len": a.seq_len, "batch": a.batch,
            "base": a.model, "corpus": a.corpus, "grad_clip": a.grad_clip,
            "eval_before": before, "eval_after": after,
            "best_step": (best or {}).get("step", a.steps),
            "best_holdout": {"nll": (best or {}).get("nll"), "hit": (best or {}).get("hit")},
            "quant": quant_info.get("summary", {}),
            "created": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    info = export_atlas_lora(peft_model, a.out, meta)
    print("[export] %s：%d 个模块 / %d 参数"
          % (info["path"], info["n_modules"], info["n_params"]), flush=True)
    with open(os.path.join(a.out, "train_meta.json"), "w", encoding="utf-8") as fh:
        json.dump({"meta": meta, "export": {k: v for k, v in info.items() if k != "names"},
                   "lora_targets": targets[:32],
                   "elapsed_sec": time.time() - t0, "script": SCRIPT},
                  fh, ensure_ascii=False, indent=1)
    print("[done] 用时 %.1fs" % (time.time() - t0), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
