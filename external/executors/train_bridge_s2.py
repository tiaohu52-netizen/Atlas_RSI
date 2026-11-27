#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""train_bridge_s2.py -- S2 joint core: B-side small LoRA + measured bridge.

This experiment resumes the joint model from the earlier run.
  - trainable: small-tower LoRA r16 (Linear except lm_head, splice-used layers)
    + bridge base + gate; big tower A stays frozen.
  - 120 steps at caller lr; every 30 steps: gate scan and gradient-share log.
  - Entry/exit: report gate-open Δloss and bridge-vs-LoRA gradient share; the
    caller decides S3 (add A-side LoRA) from the evidence.

Saves: bridge checkpoint, LoRA adapter, per-scan NDJSON, summary.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from atlas_runtime import adapters as AD
from atlas_runtime.bridges import load_bridge, save_bridge
from atlas_runtime.expert_schedule import scheduled_stack


def load_experts(cfg, device):
    loaded_models, experts = [], {}
    for edef in cfg['experts']:
        adapter = AD.resolve(edef['model'])
        kw = adapter.load_kwargs(device)
        kw.update(edef.get('load_kwargs', {}))
        loaded = adapter.load(edef['model'], device=device, **kw)
        loaded_models.append(loaded)
        model = loaded.model
        for p in edef.get('peft_paths') or ([edef['peft_path']] if edef.get('peft_path') else []):
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, p).merge_and_unload(safe_merge=True)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        experts[edef['id']] = model
    return loaded_models, experts


def apply_lora_b(model, rank, alpha, dropout, used_layers):
    from peft import LoraConfig, get_peft_model

    targets = []
    for i in used_layers:
        for sub in ('self_attn.q_k_v_proj', 'self_attn.g_proj', 'self_attn.out_proj',
                    'mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj'):
            targets.append(f'model.layers.{i}.{sub}')
    cfg = LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=dropout, bias='none',
                     task_type='CAUSAL_LM', target_modules=targets)
    wrapper = get_peft_model(model, cfg)
    wrapper.eval()
    return wrapper


def batch_loss(anchor, experts, cfg, cases, device):
    vals = []
    with torch.no_grad():
        with scheduled_stack(anchor, experts, cfg['stack_path'], cfg['sequence'],
                             cfg['layer_attributes'], attention_state=cfg.get('attention_state'),
                             bridges=cfg['bridges']):
            for c in cases:
                ids = torch.tensor([c['input_ids']], dtype=torch.long, device=device)
                labels = torch.tensor([c['labels']], dtype=torch.long, device=device)
                logits = anchor(input_ids=ids, use_cache=False).logits
                loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]),
                                       labels[:, 1:].reshape(-1), ignore_index=-100)
                vals.append(float(loss.item()))
    return sum(vals) / len(vals)


def gate_scan(anchor, experts, cfg, bridge, val_cases, device, gates):
    saved = bridge.gate_logit.detach().clone()
    out = {}
    try:
        for g in gates:
            with torch.no_grad():
                bridge.gate_logit.fill_(-30.0 if g <= 0 else math.log(g / (1.0 - g)))
            out[g] = batch_loss(anchor, experts, cfg, val_cases, device)
    finally:
        with torch.no_grad():
            bridge.gate_logit.copy_(saved)
    return out


def bridge_stats(anchor, experts, cfg, bridge, val_cases, device):
    cap = {}

    def hook(module, inp, outp):
        h = inp[0] if isinstance(inp, (tuple, list)) else inp
        cap['d'] = float((outp.float() - h.float()).pow(2).mean().sqrt())
        cap['h'] = float(h.float().pow(2).mean().sqrt())
        xn = h - module.mu.to(h.device, h.dtype)
        cap['probs'] = torch.softmax(module.router(xn.to(module.router.weight.dtype)).float(),
                                     dim=-1).mean(dim=(0, 1)).detach().cpu().tolist()

    handle = bridge.register_forward_hook(hook)
    try:
        batch_loss(anchor, experts, cfg, val_cases[:2], device)
    finally:
        handle.remove()
    cap['ratio'] = cap['d'] / cap['h'] if cap.get('h') else 0.0
    return cap


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog='train_bridge_s2 (external executor)')
    ap.add_argument('--config', required=True)
    ap.add_argument('--bridge', required=True, help='S1-trained bridge checkpoint dir')
    ap.add_argument('--train-cases', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--steps', type=int, required=True)
    ap.add_argument('--lr', type=float, required=True)
    ap.add_argument('--grad-accum', type=int, required=True)
    ap.add_argument('--grad-clip', type=float, required=True)
    ap.add_argument('--gate-scan-every', type=int, required=True)
    ap.add_argument('--val-frac', type=float, required=True)
    ap.add_argument('--lora-rank', type=int, required=True)
    ap.add_argument('--lora-alpha', type=int, required=True)
    ap.add_argument('--lora-dropout', type=float, required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--device', required=True)
    a = ap.parse_args(argv)

    torch.manual_seed(a.seed)
    random.seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(Path(a.config).read_text())
    cases = json.loads(Path(a.train_cases).read_text())
    rng = random.Random(a.seed)
    rng.shuffle(cases)
    n_val = max(2, int(len(cases) * a.val_frac))
    val_cases, fit_cases = cases[:n_val], cases[n_val:]
    print(f'[S2] fit={len(fit_cases)} val={len(val_cases)}', flush=True)

    loaded_models, experts = load_experts(cfg, a.device)
    used_layers = sorted({int(s['module'].split('.')[-1]) for s in cfg['sequence']
                          if 'module' in s and s.get('expert') == 'B'})
    print('[S2] B used layers:', used_layers, flush=True)
    wrapper = apply_lora_b(experts['B'], a.lora_rank, a.lora_alpha, a.lora_dropout, used_layers)
    experts['B'] = wrapper.base_model.model
    lora_params = [p for p in wrapper.parameters() if p.requires_grad]
    n_lora = sum(p.numel() for p in lora_params)

    bridge, _ = load_bridge(a.bridge, device=a.device, dtype=torch.float32)
    bridge.train()
    cfg['bridges'] = {cfg['bridge_id']: bridge}
    n_bridge = sum(p.numel() for p in bridge.parameters() if p.requires_grad)
    print(f'[S2] lora params={n_lora} bridge params={n_bridge}', flush=True)

    trainable = lora_params + [p for p in bridge.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=a.lr, weight_decay=0.0)

    gates = [0.0, 0.2, 0.5, 0.8]
    log = (out / 's2.observe.ndjson').open('w')
    t0 = time.monotonic()

    def record(step, **kw):
        log.write(json.dumps({'step': step, **kw}, ensure_ascii=False) + '\n')
        log.flush()

    scan0 = gate_scan(anchor := experts[cfg['shell_expert']], experts, cfg, bridge,
                      val_cases, a.device, gates)
    st0 = bridge_stats(anchor, experts, cfg, bridge, val_cases, a.device)
    record(0, phase='pre-train', gate_scan=scan0,
           delta={str(g): scan0[g] - scan0[0.0] for g in gates if g > 0},
           bridge=st0, params={'lora': n_lora, 'bridge': n_bridge},
           elapsed=round(time.monotonic() - t0, 1))
    print(f'[scan step=0] gate0={scan0[0.0]:.4f} ' +
          ' '.join(f'g{g}={scan0[g]:.4f}({scan0[g]-scan0[0.0]:+.4f})' for g in gates if g > 0),
          flush=True)

    step, micro, accum = 0, 0, 0.0
    best_val, best_step = scan0[0.5], 0
    opt.zero_grad(set_to_none=True)
    while step < a.steps:
        rng.shuffle(fit_cases)
        for case in fit_cases:
            ids = torch.tensor([case['input_ids']], dtype=torch.long, device=a.device)
            labels = torch.tensor([case['labels']], dtype=torch.long, device=a.device)
            with scheduled_stack(anchor, experts, cfg['stack_path'], cfg['sequence'],
                                 cfg['layer_attributes'], attention_state=cfg.get('attention_state'),
                                 bridges=cfg['bridges']):
                logits = anchor(input_ids=ids, use_cache=False).logits
                loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]),
                                       labels[:, 1:].reshape(-1), ignore_index=-100)
            (loss / a.grad_accum).backward()
            accum += float(loss.item())
            micro += 1
            if micro % a.grad_accum:
                continue
            g_bridge = float(torch.nn.utils.clip_grad_norm_(
                [p for p in bridge.parameters() if p.requires_grad], a.grad_clip))
            g_lora = float(torch.nn.utils.clip_grad_norm_(lora_params, a.grad_clip))
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            train_loss = accum / a.grad_accum
            accum = 0.0
            if step % a.gate_scan_every == 0 or step == a.steps:
                scan = gate_scan(anchor, experts, cfg, bridge, val_cases, a.device, gates)
                b0 = scan[0.0]
                st = bridge_stats(anchor, experts, cfg, bridge, val_cases, a.device)
                cur_gate = float(torch.sigmoid(bridge.gate_logit.detach()))
                share = g_bridge / max(g_bridge + g_lora, 1e-12)
                record(step, phase='train', train_loss=train_loss,
                       grad_bridge=g_bridge, grad_lora=g_lora, grad_share_bridge=share,
                       gate_scan=scan, delta={str(g): scan[g] - b0 for g in gates if g > 0},
                       best_gate=max((g for g in gates if g > 0), key=lambda g: -scan[g]),
                       current_gate=cur_gate, bridge=st, lr=float(opt.param_groups[0]['lr']),
                       elapsed=round(time.monotonic() - t0, 1))
                print(f'[scan step={step}] loss={train_loss:.4f} gB={g_bridge:.3f} gL={g_lora:.3f} '
                      f'share={share:.3f} gate0={b0:.4f} ' +
                      ' '.join(f'g{g}={scan[g]:.4f}({scan[g]-b0:+.4f})' for g in gates if g > 0),
                      flush=True)
                if scan[0.5] < best_val:
                    best_val, best_step = scan[0.5], step
                    save_bridge(bridge, out / 'best_bridge',
                                extra_meta={'step': step, 'val': best_val, 's2': True})
                    wrapper.save_pretrained(str(out / 'best_lora'))
            if step >= a.steps:
                break
    log.close()

    final_scan = gate_scan(anchor, experts, cfg, bridge, val_cases, a.device, gates)
    deltas = {g: final_scan[g] - final_scan[0.0] for g in gates if g > 0}
    save_bridge(bridge, out / 'bridge', extra_meta={'step': step, 's2_final': True})
    wrapper.save_pretrained(str(out / 'lora_adapter'))
    summary = {'s2_completed': True, 'steps': step, 'lora_rank': a.lora_rank,
               'lora_params': n_lora, 'bridge_params': n_bridge,
               'best_step': best_step, 'best_val_at_gate0.5': best_val,
               'final_gate_scan': final_scan,
               'final_delta': deltas,
               'best_gate': max((g for g in gates if g > 0), key=lambda g: -final_scan[g]),
               'elapsed_sec': round(time.monotonic() - t0, 1)}
    (out / 's2.summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps({'deltas': deltas, 'best_gate': summary['best_gate'],
                      'best_step': best_step, 'best_val': best_val}, indent=2))
    for lm in loaded_models:
        lm.detach(); lm.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
