#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""train_bridge.py -- External training executor for a short Loop-MoE bridge layer.

Boundary compliance (external/executors/README.md, DESIGN §3.2 PY-3):
  - Lives outside atlas_runtime; never imported by atlas_runtime or worker ops.
  - Base model and expert weights stay completely frozen (requires_grad=False).
  - Optional cfg["frozen_bridges"]: pre-trained bridge checkpoints loaded frozen
    into the schedule, so the carrier adapts to the loop WITH the bridge in place.
  - Trains ONLY either:
      (a) carrier=external : a small shape-preserving bridge module (bridges.py)
          inserted into scheduled_stack; OR
      (b) carrier=internal : a tiny targeted LoRA increment attached only to
          caller-declared internal submodules on the round-1 expert.
  - Saves trained weights + manifest + training trajectory + a norm-matched random
    control artifact for downstream controlled evaluation via Atlas worker ops.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from atlas_runtime import adapters as AD  # noqa: E402
from atlas_runtime.bridges import (     # noqa: E402
    build_bridge,
    build_matched_random_bridge,
    load_bridge,
    save_bridge,
)
from atlas_runtime.expert_schedule import scheduled_stack  # noqa: E402


def _eval_cases(anchor, experts, stack_path, sequence, layer_attrs, attn_state,
                bridges, cases, device) -> Dict[str, Any]:
    import torch
    import torch.nn.functional as F

    by_bucket: Dict[str, List[float]] = {}
    all_losses: List[float] = []
    with torch.no_grad():
        with scheduled_stack(anchor, experts, stack_path, sequence, layer_attrs,
                             attention_state=attn_state, bridges=bridges):
            for c in cases:
                ids = torch.tensor([c["input_ids"]], dtype=torch.long, device=device)
                labels = torch.tensor([c["labels"]], dtype=torch.long, device=device)
                logits = anchor(input_ids=ids, use_cache=False).logits
                loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]),
                                       labels[:, 1:].reshape(-1), ignore_index=-100)
                v = float(loss.item())
                all_losses.append(v)
                bucket = "sft" if c["id"].startswith("tsft") else "web"
                by_bucket.setdefault(bucket, []).append(v)
    out = {"mean": sum(all_losses) / max(1, len(all_losses)), "n": len(all_losses)}
    for b, vs in by_bucket.items():
        out[b] = sum(vs) / len(vs)
    return out


def _save_internal_peft_and_random(peft_model, target_modules: List[str], rank: int, alpha: int,
                                   out_dir: Path, seed: int, extra_meta: Dict[str, Any]):
    import torch

    out_dir.mkdir(parents=True, exist_ok=True)
    peft_model.save_pretrained(str(out_dir))
    (out_dir / "bridge_meta.json").write_text(json.dumps({
        "carrier": "internal_peft",
        "target_modules": list(target_modules),
        "rank": rank,
        "alpha": alpha,
        "trainable_params": sum(p.numel() for p in peft_model.parameters() if p.requires_grad),
        **extra_meta,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    # Build a norm-matched random PEFT control in sibling dir if requested
    rand_dir = out_dir.parent / (out_dir.name + "_matched_random")
    rand_dir.mkdir(parents=True, exist_ok=True)
    saved_state = {k: v.detach().clone() for k, v in peft_model.state_dict().items()
                   if "lora_A" in k or "lora_B" in k}
    gen = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for name, p in peft_model.named_parameters():
            if not p.requires_grad:
                continue
            ref_norm = float(p.detach().float().norm().item())
            if ref_norm == 0.0:
                p.zero_()
            else:
                noise = torch.randn(p.shape, generator=gen, dtype=torch.float32)
                nnorm = float(noise.norm().item())
                p.copy_((noise * (ref_norm / nnorm)).to(dtype=p.dtype, device=p.device))
    peft_model.save_pretrained(str(rand_dir))
    (rand_dir / "bridge_meta.json").write_text(json.dumps({
        "carrier": "internal_peft_matched_random",
        "ref": str(out_dir),
        "seed": seed,
        "target_modules": list(target_modules),
        "rank": rank,
        "alpha": alpha,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    # Restore trained weights
    with torch.no_grad():
        cur = dict(peft_model.named_parameters())
        for k, v in saved_state.items():
            if k in cur:
                cur[k].copy_(v)


def _deep_sup_head(anchor, stack_path):
    """深监督辅助头：与真实输出同口径（最终 norm + lm_head）。

    返回 (norm_module, head_module)。norm 取 stack 父模块（decoder）的 .norm；
    head 用 anchor.lm_head（tie_word_embeddings 时其权重即 embedding，与 forward 一致）。
    不硬编码模型路径：decoder 由 caller 声明的 stack_path 父路径解析。
    """
    parent_path, _, _ = stack_path.rpartition(".")
    decoder = anchor.get_submodule(parent_path) if parent_path else anchor
    return decoder.norm, anchor.lm_head


def _aux_ce_loss(norm, head, hidden, labels):
    """round1 出口隐状态的辅助 CE（深监督）：喂梯度进 loop，打破近恒等直通。"""
    import torch.nn.functional as F
    h = norm(hidden.to(head.weight.dtype))
    logits = head(h)
    return F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]),
                           labels[:, 1:].reshape(-1), ignore_index=-100)


def _grad_align_loss(logits, base_logits, labels):
    """梯度对齐辅助损失：1 − cos(LoRA logit 效应, CE 梯度响应)。

    直接针对测得的 path cos≈0：把适应路径(path = logits − base_logits)掰向降 CE
    的梯度方向(−g = onehot − softmax)。response detach 作固定目标方向，梯度只经
    path 流回 LoRA。这是训练目标（需可微），用 torch cos；IR 只用于测量读数。
    """
    import torch.nn.functional as F
    lg = logits[:, :-1].float()
    base = base_logits[:, :-1].float()
    tgt = labels[:, 1:]
    valid = tgt != -100
    probs = F.softmax(lg, dim=-1)
    onehot = F.one_hot(tgt.clamp(min=0), num_classes=lg.shape[-1]).float()
    response = (onehot - probs).detach()[valid].reshape(-1)
    path = (lg - base)[valid].reshape(-1)
    if float(path.norm()) <= 0 or float(response.norm()) <= 0:
        return logits.sum() * 0.0
    cos = F.cosine_similarity(path.unsqueeze(0), response.unsqueeze(0), dim=-1).squeeze()
    return 1.0 - cos


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="train_bridge (external executor)")
    ap.add_argument("--config", required=True, help="JSON describing experts, sequence, bridge/internal spec")
    ap.add_argument("--cases", required=True, help="JSON list of training cases (input_ids + labels)")
    ap.add_argument("--out", required=True, help="Output directory for checkpoints + trajectory")
    ap.add_argument("--epochs", type=int, required=True)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--grad-accum", type=int, required=True)
    ap.add_argument("--grad-clip", type=float, required=True)
    ap.add_argument("--weight-decay", type=float, required=True)
    ap.add_argument("--warmup-frac", type=float, required=True)
    ap.add_argument("--val-frac", type=float, required=True)
    ap.add_argument("--eval-every-steps", type=int, required=True)
    ap.add_argument("--max-steps", type=int, default=0, help="Optional cap on optimizer steps (0 = full epochs)")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--device", required=True)
    a = ap.parse_args(argv)

    import numpy as np
    import torch
    import torch.nn.functional as F

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    rng = random.Random(a.seed)

    cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
    all_cases = json.loads(Path(a.cases).read_text(encoding="utf-8"))
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Deterministic stratified split of train cases into train_fit / train_val (never touches confirm/discovery!)
    sft_c = [c for c in all_cases if c["id"].startswith("tsft")]
    web_c = [c for c in all_cases if not c["id"].startswith("tsft")]
    rng.shuffle(sft_c)
    rng.shuffle(web_c)
    nv_sft = max(2, int(len(sft_c) * a.val_frac))
    nv_web = max(2, int(len(web_c) * a.val_frac))
    val_cases = sft_c[:nv_sft] + web_c[:nv_web]
    fit_cases = sft_c[nv_sft:] + web_c[nv_web:]
    print(f"[data] fit={len(fit_cases)} (sft={len(sft_c)-nv_sft}, web={len(web_c)-nv_web}) | "
          f"val={len(val_cases)} (sft={nv_sft}, web={nv_web})", flush=True)

    # Load frozen base/experts
    loaded_models, experts = [], {}
    for edef in cfg["experts"]:
        adapter = AD.resolve(edef["model"])
        kwargs = adapter.load_kwargs(a.device)
        kwargs.update(edef.get("load_kwargs", {}))
        loaded = adapter.load(edef["model"], device=a.device, **kwargs)
        loaded_models.append(loaded)
        model = loaded.model
        if edef.get("peft_path"):
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, edef["peft_path"]).merge_and_unload(safe_merge=True)
            loaded.model = model
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        experts[edef["id"]] = model

    anchor = experts[cfg["shell_expert"]]
    anchor_dtype = next(anchor.parameters()).dtype
    carrier = cfg["carrier"]  # "external" or "internal"
    bridges: Dict[str, Any] = {}
    peft_wrapper = None

    if carrier == "external":
        bcfg = cfg["bridge"]
        bridge_mod = build_bridge(bcfg["spec"], device=a.device, dtype=anchor_dtype)
        bridge_mod.train()
        bridges[bcfg["id"]] = bridge_mod
        trainable_params = [p for p in bridge_mod.parameters() if p.requires_grad]
    elif carrier == "internal":
        from peft import LoraConfig, get_peft_model
        icfg = cfg["internal"]
        target_expert = experts[icfg["expert_id"]]
        lcfg = LoraConfig(
            r=int(icfg["rank"]),
            lora_alpha=int(icfg["alpha"]),
            lora_dropout=float(icfg["dropout"]),
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=list(icfg["target_modules"]),
        )
        peft_wrapper = get_peft_model(target_expert, lcfg)
        # Keep dropout=0 and eval mode on inner layers so LoopAttentionState matches eval identically;
        # trainable LoRA weights still have requires_grad=True.
        peft_wrapper.eval()
        experts[icfg["expert_id"]] = peft_wrapper.base_model.model
        trainable_params = [p for p in peft_wrapper.parameters() if p.requires_grad]
    else:
        raise ValueError("unknown carrier %r" % (carrier,))

    frozen_bridge_manifests: Dict[str, Any] = {}
    for fb in cfg.get("frozen_bridges", []):
        bmod, bman = load_bridge(fb["path"], device=a.device, dtype=anchor_dtype)
        bmod.eval()
        for p in bmod.parameters():
            p.requires_grad_(False)
        bridges[fb["id"]] = bmod
        frozen_bridge_manifests[fb["id"]] = bman
    if frozen_bridge_manifests:
        print(f"[bridge] frozen_bridges={list(frozen_bridge_manifests)}", flush=True)

    n_trainable = sum(p.numel() for p in trainable_params)
    print(f"[bridge] carrier={carrier} trainable_params={n_trainable:,}", flush=True)
    assert n_trainable > 0

    stack_path = cfg["stack_path"]
    layer_attrs = cfg["layer_attributes"]
    sequence = cfg["sequence"]
    attn_state = cfg.get("attention_state")

    # 可选深监督：tap 指定虚拟步出口隐状态（带梯度）→ 辅助 CE 喂进 loop。
    # caller 声明 step_index/weight；缺省关闭，不影响既有训练。
    ds_cfg = cfg.get("deep_supervision")
    ds_norm = ds_head = None
    ds_idx = ds_weight = 0
    if ds_cfg is not None:
        ds_idx = int(ds_cfg["step_index"])
        ds_weight = float(ds_cfg["weight"])
        if not (0 <= ds_idx < len(sequence)):
            raise ValueError("deep_supervision.step_index 超出 schedule 范围")
        ds_norm, ds_head = _deep_sup_head(anchor, stack_path)
        print(f"[deep-sup] step_index={ds_idx} weight={ds_weight}", flush=True)

    # 可选梯度对齐：辅助损失把 LoRA logit 效应掰向 CE 梯度响应（针对 path cos≈0）。
    # 仅 internal LoRA carrier（需 disable_adapter 取 base logits）。
    ga_cfg = cfg.get("gradient_alignment")
    ga_weight = 0.0
    if ga_cfg is not None:
        ga_weight = float(ga_cfg["weight"])
        if carrier != "internal":
            raise ValueError("gradient_alignment 仅支持 internal LoRA carrier")
        print(f"[grad-align] weight={ga_weight}", flush=True)

    # Baseline check at step 0 (must match untrained gkv loop!)
    val0 = _eval_cases(anchor, experts, stack_path, sequence, layer_attrs, attn_state,
                       bridges, val_cases, a.device)
    print(f"[val step=0] mean={val0['mean']:.4f} sft={val0.get('sft', 0):.4f} "
          f"web={val0.get('web', 0):.4f}", flush=True)

    total_micro = len(fit_cases) * a.epochs
    est_opt_steps = max(1, math.ceil(total_micro / a.grad_accum))
    if a.max_steps > 0:
        est_opt_steps = min(est_opt_steps, a.max_steps)

    opt = torch.optim.AdamW(trainable_params, lr=a.lr, weight_decay=a.weight_decay)

    def lr_scale(step_idx):
        warmup = max(1, int(est_opt_steps * a.warmup_frac))
        if step_idx < warmup:
            return float(step_idx + 1) / float(warmup)
        prog = float(step_idx - warmup) / float(max(1, est_opt_steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_scale)

    best_val = val0["mean"]
    best_step = 0
    trajectory = [{"step": 0, "val": val0, "lr": a.lr * lr_scale(0)}]

    def save_ckpt(tag: str, extra: Dict[str, Any]):
        sub = out_dir / tag
        if carrier == "external":
            save_bridge(bridges[cfg["bridge"]["id"]], sub, extra_meta=extra)
            if tag == "best":
                rand_mod = build_matched_random_bridge(bridges[cfg["bridge"]["id"]], seed=a.seed + 999,
                                                       device="cpu", dtype=anchor_dtype)
                save_bridge(rand_mod, out_dir / "best_matched_random",
                            extra_meta={"matched_to": str(sub), "seed": a.seed + 999})
        else:
            icfg = cfg["internal"]
            _save_internal_peft_and_random(peft_wrapper, icfg["target_modules"],
                                           int(icfg["rank"]), int(icfg["alpha"]),
                                           sub, a.seed + 999, extra)

    save_ckpt("step0", {"val": val0})
    save_ckpt("best", {"val": val0, "note": "step0 baseline"})

    opt_step = 0
    micro = 0
    accum_loss = 0.0
    accum_aux = 0.0
    accum_ga = 0.0
    t0 = time.monotonic()
    opt.zero_grad(set_to_none=True)

    for epoch in range(a.epochs):
        order = list(fit_cases)
        rng.shuffle(order)
        for case in order:
            ids = torch.tensor([case["input_ids"]], dtype=torch.long, device=a.device)
            labels = torch.tensor([case["labels"]], dtype=torch.long, device=a.device)
            with scheduled_stack(anchor, experts, stack_path, sequence, layer_attrs,
                                 attention_state=attn_state, bridges=bridges):
                ds_handle = None
                ds_cap = {}
                if ds_cfg is not None:
                    pp, _, fld = stack_path.rpartition(".")
                    steps = getattr(anchor.get_submodule(pp) if pp else anchor, fld)

                    def _cap(_m, _i, out):
                        ds_cap["h"] = out[0] if isinstance(out, tuple) else out

                    ds_handle = steps[ds_idx].register_forward_hook(_cap)
                logits = anchor(input_ids=ids, use_cache=False).logits
                loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]),
                                       labels[:, 1:].reshape(-1), ignore_index=-100)
                if ds_cfg is not None:
                    ds_handle.remove()
                    aux = _aux_ce_loss(ds_norm, ds_head, ds_cap["h"], labels)
                    loss = loss + ds_weight * aux
                    accum_aux += float(aux.item())
                if ga_cfg is not None:
                    with peft_wrapper.disable_adapter():
                        with torch.no_grad():
                            base_logits = anchor(input_ids=ids, use_cache=False).logits
                    ga = _grad_align_loss(logits, base_logits, labels)
                    loss = loss + ga_weight * ga
                    accum_ga += float(ga.item())
            (loss / a.grad_accum).backward()
            accum_loss += float(loss.item())
            micro += 1

            if micro % a.grad_accum == 0:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, a.grad_clip).item())
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                opt_step += 1
                train_loss = accum_loss / a.grad_accum
                train_aux = accum_aux / a.grad_accum if ds_cfg is not None else None
                train_ga = accum_ga / a.grad_accum if ga_cfg is not None else None
                accum_loss = 0.0
                accum_aux = 0.0
                accum_ga = 0.0

                if opt_step % a.eval_every_steps == 0 or (a.max_steps > 0 and opt_step >= a.max_steps):
                    if carrier == "external":
                        bridges[cfg["bridge"]["id"]].eval()
                    val_m = _eval_cases(anchor, experts, stack_path, sequence, layer_attrs,
                                        attn_state, bridges, val_cases, a.device)
                    if carrier == "external":
                        bridges[cfg["bridge"]["id"]].train()
                    trajectory.append({"step": opt_step, "epoch": epoch, "train_loss": train_loss,
                                       "train_aux": train_aux, "train_ga": train_ga,
                                       "grad_norm": grad_norm, "val": val_m,
                                       "lr": float(opt.param_groups[0]["lr"]),
                                       "elapsed_sec": round(time.monotonic() - t0, 1)})
                    improved = val_m["mean"] < best_val
                    aux_tag = f" aux={train_aux:.4f}" if train_aux is not None else ""
                    ga_tag = f" ga={train_ga:.4f}" if train_ga is not None else ""
                    print(f"[step={opt_step:3d}] train={train_loss:.4f}{aux_tag}{ga_tag} gnorm={grad_norm:.3f} | "
                          f"val mean={val_m['mean']:.4f} sft={val_m.get('sft',0):.4f} "
                          f"web={val_m.get('web',0):.4f} {'*BEST*' if improved else ''}", flush=True)
                    if improved:
                        best_val = val_m["mean"]
                        best_step = opt_step
                        save_ckpt("best", {"step": opt_step, "val": val_m})
                else:
                    aux_tag = f" aux={train_aux:.4f}" if train_aux is not None else ""
                    ga_tag = f" ga={train_ga:.4f}" if train_ga is not None else ""
                    print(f"[step={opt_step:3d}] train={train_loss:.4f}{aux_tag}{ga_tag} gnorm={grad_norm:.3f}", flush=True)

                if a.max_steps > 0 and opt_step >= a.max_steps:
                    break
        if a.max_steps > 0 and opt_step >= a.max_steps:
            break

    # Final validation evaluation & final checkpoint
    if carrier == "external":
        bridges[cfg["bridge"]["id"]].eval()
    val_final = _eval_cases(anchor, experts, stack_path, sequence, layer_attrs,
                            attn_state, bridges, val_cases, a.device)
    save_ckpt("final", {"step": opt_step, "val": val_final})
    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3) if str(a.device).startswith("cuda") else 0.0
    summary = {
        "carrier": carrier,
        "trainable_params": n_trainable,
        "frozen_bridges": frozen_bridge_manifests,
        "opt_steps": opt_step,
        "best_step": best_step,
        "best_val": best_val,
        "val_step0": val0,
        "val_final": val_final,
        "peak_gpu_gb": round(peak_gb, 2),
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "trajectory": trajectory,
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[done] best_step={best_step} best_val={best_val:.4f} (from {val0['mean']:.4f}) "
          f"peak_gpu={peak_gb:.2f}GB time={summary['elapsed_sec']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
