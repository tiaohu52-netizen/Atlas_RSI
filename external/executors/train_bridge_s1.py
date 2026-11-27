#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""train_bridge_s1.py -- S1 bridge alignment for a measured coupling operator.

This experiment trains the bridge with the two base models held fixed.
  - Only the bridge is trainable; both towers stay frozen.
  - 20-40 probe steps at a caller-given lr.
  - Every N steps: gate scan at {0.0, 0.2, 0.5, 0.8}; criterion:
      gate 0.2/0.5 Δloss (vs gate=0) turns negative and the best gate moves up.
  - If the criterion never holds: the bridge is `not_identifiable` on this
    task/placement; change depth/placement/heads instead of training longer.

Observation: NDJSON per scan with gate losses, deltas, grad norm, bridge
displacement ratio and router distribution (no derived L2 in this file; the
scan values are raw measured losses, aggregation left to the reader/IR).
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
from atlas_runtime.bridges import load_bridge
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
        if edef.get('peft_path'):
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, edef['peft_path']).merge_and_unload(safe_merge=True)
            loaded.model = model
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        experts[edef['id']] = model
    return loaded_models, experts


def batch_loss(anchor, experts, cfg, cases, device):
    losses = []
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
                losses.append(float(loss.item()))
    return sum(losses) / len(losses)


def gate_scan(anchor, experts, cfg, bridge, val_cases, device, gates):
    saved = bridge.gate_logit.detach().clone()
    out = {}
    try:
        for g in gates:
            with torch.no_grad():
                if g <= 0.0:
                    bridge.gate_logit.fill_(-30.0)
                else:
                    bridge.gate_logit.fill_(math.log(g / (1.0 - g)))
            out[g] = batch_loss(anchor, experts, cfg, val_cases, device)
    finally:
        with torch.no_grad():
            bridge.gate_logit.copy_(saved)
    return out


def bridge_stats(anchor, experts, cfg, bridge, val_cases, device, gate_value):
    """Measure injection RMS / residual RMS at the bridge step and router means."""
    stats = {}
    saved = bridge.gate_logit.detach().clone()
    with torch.no_grad():
        if gate_value <= 0.0:
            bridge.gate_logit.fill_(-30.0)
        else:
            bridge.gate_logit.fill_(math.log(gate_value / (1.0 - gate_value)))
        cap = {'in': None, 'out': None, 'probs': None, 'delta_rms': [], 'h_rms': []}

        def hook(module, inp, outp):
            h = inp[0] if isinstance(inp, (tuple, list)) else inp
            cap['in'] = h.detach().float()
            cap['out'] = outp.detach().float()
            cap['delta_rms'].append(float((outp.float() - h.float()).pow(2).mean().sqrt()))
            cap['h_rms'].append(float(h.float().pow(2).mean().sqrt()))
            xn = h - module.mu.to(h.device, h.dtype)
            probs = torch.softmax(module.router(xn).float(), dim=-1)
            cap['probs'] = probs.mean(dim=(0, 1)).detach().cpu()

        handle = bridge.register_forward_hook(hook)
        try:
            batch_loss(anchor, experts, cfg, val_cases[:2], device)
        finally:
            handle.remove()
        with torch.no_grad():
            bridge.gate_logit.copy_(saved)
    dr = cap['delta_rms'][0] if cap['delta_rms'] else 0.0
    hr = cap['h_rms'][0] if cap['h_rms'] else 0.0
    stats = {'delta_rms': dr, 'residual_rms': hr, 'injection_ratio': (dr / hr if hr > 0 else 0.0),
             'router_mean': (cap['probs'].tolist() if cap['probs'] is not None else None)}
    return stats


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog='train_bridge_s1 (external executor)')
    ap.add_argument('--config', required=True)
    ap.add_argument('--bridge', required=True)
    ap.add_argument('--train-cases', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--steps', type=int, required=True)
    ap.add_argument('--lr', type=float, required=True)
    ap.add_argument('--grad-accum', type=int, required=True)
    ap.add_argument('--grad-clip', type=float, required=True)
    ap.add_argument('--gate-scan-every', type=int, required=True)
    ap.add_argument('--val-frac', type=float, required=True)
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
    val_cases = cases[:n_val]
    fit_cases = cases[n_val:]
    print(f'[S1] fit={len(fit_cases)} val={len(val_cases)}', flush=True)

    loaded_models, experts = load_experts(cfg, a.device)
    anchor = experts[cfg['shell_expert']]
    bridge, man = load_bridge(a.bridge, device=a.device, dtype=torch.float32)
    bridge.train()
    bkey = cfg['bridge_id']
    cfg['bridges'] = {bkey: bridge}
    assert sum(1 for s in cfg['sequence'] if 'bridge' in s) == 1
    trainable = [p for p in bridge.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable)
    print(f'[S1] bridge params={n_trainable} gate_init={float(torch.sigmoid(bridge.gate_logit)):.3f}',
          flush=True)

    gates = [0.0, 0.2, 0.5, 0.8]
    log_path = out / 's1.observe.ndjson'
    log = log_path.open('w')

    def record(step, **kw):
        log.write(json.dumps({'step': step, **kw}, ensure_ascii=False) + '\n')
        log.flush()

    t0 = time.monotonic()
    scan0 = gate_scan(anchor, experts, cfg, bridge, val_cases, a.device, gates)
    base = scan0[0.0]
    st0 = bridge_stats(anchor, experts, cfg, bridge, val_cases, a.device, 0.5)
    record(0, phase='pre-train', gate_scan=scan0,
           delta={str(g): scan0[g] - base for g in gates if g > 0},
           best_gate=max((g for g in gates if g > 0), key=lambda g: -scan0[g]),
           bridge=st0, elapsed=round(time.monotonic() - t0, 1))
    print(f'[scan step=0] gate0={base:.4f} ' +
          ' '.join(f'g{g}={scan0[g]:.4f}({scan0[g]-base:+.4f})' for g in gates if g > 0), flush=True)

    opt = torch.optim.AdamW(trainable, lr=a.lr, weight_decay=0.0)
    step = 0
    micro = 0
    accum = 0.0
    best_val = scan0[0.5]
    best_step = 0
    opt.zero_grad(set_to_none=True)
    stop = False
    while step < a.steps and not stop:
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
            gnorm = float(torch.nn.utils.clip_grad_norm_(trainable, a.grad_clip))
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            train_loss = accum / a.grad_accum
            accum = 0.0
            if step % a.gate_scan_every == 0 or step == a.steps:
                scan = gate_scan(anchor, experts, cfg, bridge, val_cases, a.device, gates)
                b = scan[0.0]
                cur_gate = float(torch.sigmoid(bridge.gate_logit.detach()))
                st = bridge_stats(anchor, experts, cfg, bridge, val_cases, a.device, cur_gate)
                record(step, phase='train', train_loss=train_loss, grad_norm=gnorm,
                       gate_scan=scan,
                       delta={str(g): scan[g] - b for g in gates if g > 0},
                       best_gate=max((g for g in gates if g > 0), key=lambda g: -scan[g]),
                       current_gate=cur_gate, bridge=st,
                       lr=float(opt.param_groups[0]['lr']),
                       elapsed=round(time.monotonic() - t0, 1))
                print(f'[scan step={step}] loss={train_loss:.4f} gnorm={gnorm:.3f} '
                      f'gate0={b:.4f} ' +
                      ' '.join(f'g{g}={scan[g]:.4f}({scan[g]-b:+.4f})' for g in gates if g > 0),
                      flush=True)
                if scan[0.5] < best_val:
                    best_val = scan[0.5]
                    best_step = step
                    with torch.no_grad():
                        torch.save({'state_dict': bridge.state_dict(), 'spec': bridge.spec,
                                    'step': step, 'val': best_val}, out / 'best.pt')
            if step >= a.steps:
                stop = True
                break
    log.close()

    final_scan = gate_scan(anchor, experts, cfg, bridge, val_cases, a.device, gates)
    final_base = final_scan[0.0]
    final_deltas = {g: final_scan[g] - final_base for g in gates if g > 0}
    decided = {'gate_scan': final_scan, 'delta': final_deltas,
               'best_gate': max((g for g in gates if g > 0), key=lambda g: -final_scan[g])}
    passed = (final_deltas[0.2] < 0.0 and final_deltas[0.5] < 0.0
              and decided['best_gate'] >= 0.2)
    summary = {'s1_passed': bool(passed), 'best_step': best_step,
               'best_val_at_gate0.5': best_val, 'final': decided,
               'params': n_trainable, 'steps_run': step,
               'elapsed_sec': round(time.monotonic() - t0, 1),
               'bridge_manifest': man,
               'note': ('gate 0.2/0.5 deltas negative and best gate moved up'
                        if passed else
                        'not_identifiable on this task/placement: change depth/placement/heads, '
                        'do not train longer')}
    (out / 's1.summary.json').write_text(json.dumps(summary, indent=2))
    with torch.no_grad():
        torch.save({'state_dict': bridge.state_dict(), 'spec': bridge.spec,
                    'step': step, 'val': final_scan[0.5]}, out / 'final.pt')
    print(json.dumps({'s1_passed': passed, 'best_gate': decided['best_gate'],
                      'delta_0.2': final_deltas[0.2], 'delta_0.5': final_deltas[0.5],
                      'delta_0.8': final_deltas[0.8]}, indent=2))
    for lm in loaded_models:
        lm.detach(); lm.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
