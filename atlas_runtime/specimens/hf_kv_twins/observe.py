"""External reader of PUBLIC measurement sessions. No independent model forward here.

Both arms and the cache control pass ordinary worker requests through the same
measurement handler. Derived comparisons consume retained bytes, not another
copy of the model, and the anchor never manufactures a prediction.
"""
from __future__ import annotations

import math
import struct
import time
from pathlib import Path

from atlas_runtime.adapters import registry
from atlas_runtime.contract.generated import schema_id
from .experiment import addresses, envelope
from .layout import BASE
from .snapshot_io import load_json, new_json, sha


def capture_request(root, m, arm, prefix, out):
    case = m['case']
    at = case['position'] - prefix
    select = [{'axis': 'batch', 'index': {'at': 0}}, {'axis': 'position', 'index': {'at': at}}]
    geom = m['conditions']['geometry']
    vocab = load_json(root / 'states' / arm / 'config.json')['vocab_size']
    def tap(name, tensor, meta, width):
        return {'id': name, 'tensor': tensor, 'meta': meta, 'selectors': select, 'summary': ['shape'],
                'when': {'event': 'forward', 'phase': 'before'},
                'payload': {'mode': 'slice', 'max_bytes': width * 4}}  # declared fp32 payload budget
    taps = [tap('heads', f"model.layers.{case['layer']}.self_attn.o_proj", {'direction': 'input'},
                geom['heads'] * geom['dim']),
            # 'activation:' resolves to named_modules()[''], the actual CausalLM return (not a norm).
            tap('logits', 'activation:', {'output_field': 'logits'}, vocab)]
    state = m['states'][arm]
    return {'op': 'measurement', 'mode': 'capture', 'model': registry.compose('foundry', root / 'states' / arm),
            'input_ids': case['input_ids'], 'device': m['conditions']['execution']['device'],
            'forward_context': {'position_ids': case['position_ids'], 'cached_prefix_length': prefix},
            'capture': {'schema': schema_id('capture_taps'), 'taps': taps, 'interventions': [], 'hardware': []},
            'expected_model_digest': state['model_digest'], 'expected_config_digest': state['config_digest'],
            'out': str(out)}


def _values(artifact):
    if artifact['status'] != 'observed' or artifact['dtype'] != 'float32' or artifact['shape'][:2] != [1, 1]:
        raise ValueError(f"missing/unsupported actual reading: {artifact}")
    raw = Path(artifact['payload_path']).read_bytes()
    if sha(raw) != artifact['digest'] or len(raw) != math.prod(artifact['shape']) * 4:
        raise ValueError('capture payload digest/size mismatch')
    values = [v for v, in struct.iter_unpack('<f', raw)]
    if not all(math.isfinite(v) for v in values):
        raise ValueError('nonfinite captured value')
    return values


def _maxdiff(left, right):
    if len(left) != len(right):
        raise ValueError('different captured shapes cannot be compared')
    return max(abs(x - y) for x, y in zip(left, right))


def _extract(worker, req, out):
    out.mkdir(parents=True, exist_ok=False)
    new_json(out / 'request.json', req)
    started = time.perf_counter_ns()
    rows = worker.handle(req)
    elapsed = time.perf_counter_ns() - started
    session = load_json(out / 'session.json')
    if (session['status'] != 'ready' or session['model']['fingerprint'] != req['expected_model_digest'] or
            session['meta']['foundry']['specimen_state']['config_digest'] != req['expected_config_digest']):
        raise ValueError(f'capture not ready for the named snapshot: {out}; inspect session.json')
    values = {a['id']: _values(a) for a in session['artifacts']}
    return values, {'session_path': str(out / 'session.json'), 'session_id': session['id'],
                    'capture_request': str(out / 'request.json'), 'input_digest': session['input_digest'],
                    'model_digest': session['model']['fingerprint'], 'forward_context': session['meta']['forward_context'],
                    'n_forward': rows[-1]['done']['n_forward'], 'handler_elapsed_ns': elapsed,
                    'payloads': {a['id']: a['digest'] for a in session['artifacts']}}


def observe(worker, root, m, out):
    out.mkdir(parents=True, exist_ok=False)
    case, geometry = m['case'], m['conditions']['geometry']
    h, d = geometry['heads'], geometry['dim']
    sessions, readings, named = {}, {}, {}
    for arm in BASE:
        sessions[arm] = {}
        req = capture_request(root, m, arm, 0, out / arm / 'full')
        try:
            values, info = _extract(worker, req, out / arm / 'full')
            sessions[arm]['full'] = info
            readings[arm] = values
            heads = values['heads']
            if len(heads) != h * d:
                raise ValueError('captured o_proj input disagrees with head geometry')
            named[arm] = {f'head.{q}': heads[q * d + case['edit']['v_component']] for q in range(h)}
            named[arm][f"logit.{case['logit_token']}"] = values['logits'][case['logit_token']]
            prefix = case.get('cached_prefix_length')
            if prefix is not None:
                req = capture_request(root, m, arm, prefix, out / arm / 'cached')
                cached, info = _extract(worker, req, out / arm / 'cached')
                info['max_abs_vs_uncached'] = {tap: _maxdiff(values[tap], cached[tap]) for tap in values}
                sessions[arm]['cached'] = info
        finally:
            worker.unload(req['model'])
    anchor = envelope(m)
    for arm, name, addr in addresses(m):
        baseline = BASE[arm]
        v = named[arm][name]
        anchor['observations'].append(dict(addr, value=v if baseline is None else v - named[baseline][name]))
    contrasts = {}
    pairs = [(arm, base) for arm, base in BASE.items() if base] + [('sync_edit', 'shared_edit')]
    for arm, base in pairs:
        contrasts[f'{arm}-{base}'] = {tap: _maxdiff(readings[arm][tap], readings[base][tap])
                                       for tap in ('heads', 'logits')}
    report = {'producer': m['producer'], 'prepared': str(root / 'prepared.json'),
              'conditions': m['conditions'], 'conditions_digest': m['conditions_digest'],
              'reference': 'own baseline (named by baseline_by_state); no oracle values in this artifact',
              'uncertainty': 'no numerical uncertainty bound measured; reporting observed differences only',
              'sessions': sessions, 'named_raw': named, 'max_abs_contrasts': contrasts,
              'scope': 'one unpadded input at one sequence index; full returned vocabulary and o_proj input',
              'anchor': anchor}
    new_json(out / 'report.json', report)
    new_json(out / 'anchor.json', anchor)
    return report
