"""Bind experiment identities before measurement; no oracle or observations here."""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from .construct import build_states
from .layout import BASE, Layout, digest
from .snapshot_io import load_json, new_json


CONDITION = 'HF Llama grouped-KV block copy; named physical V edit'
TRANSFER = 'atlas.specimen_transfer/1'


def runtime(device):
    import torch
    import transformers
    return {'device': device, 'load_dtype': 'float32', 'attention_implementation': 'eager',
            'torch': str(torch.__version__), 'transformers': transformers.__version__,
            'eval': True, 'batch': 1, 'mask': 'causal, all supplied tokens visible (no padding)',
            'cache': 'fresh per state; never reuse across edits', 'cpu_threads': torch.get_num_threads(),
            'matmul_precision': torch.get_float32_matmul_precision()}


def make_conditions(case, lay, states, execution):
    return {'case': case, 'geometry': asdict(lay), 'execution': execution,
            'states': {a: {k: states[a][k] for k in ('model_digest', 'config_digest')} for a in BASE},
            'readout': 'named o_proj input component per query head and returned logits at sequence index',
            'baseline_by_state': BASE}


def envelope(manifest):
    return dict(schema=TRANSFER, **{k: manifest[k] for k in ('source', 'condition', 'model_digest')},
                predictions=[], observations=[])


def addresses(manifest):
    for arm, baseline in BASE.items():
        suffix = 'value' if baseline is None else 'delta'
        names = [f'head.{q}' for q in range(manifest['conditions']['geometry']['heads'])]
        names.append(f"logit.{manifest['case']['logit_token']}")
        for name in names:
            target = f'{name}.{suffix}'
            yield arm, name, {'case_id': f'{arm}/{target}', 'target': target,
                              'model_digest': manifest['model_digest'],
                              'conditions_digest': manifest['conditions_digest']}


def prepare(req, device):
    if req.get('authority') != 'create_new_snapshots':
        raise PermissionError('prepare/run requires authority=create_new_snapshots (external producer; new directory only)')
    root = Path(req['out']).resolve()
    case = req['case']
    lay, states, origin = build_states(req['parent'], case, root)
    conditions = make_conditions(case, lay, states, runtime(device))
    manifest = {'producer': 'hf_kv_twins/1', 'source': origin['kind'], 'origin': origin,
                'condition': CONDITION, 'model_digest': states['parent']['model_digest'],
                'states': states, 'case': case, 'conditions': conditions, 'conditions_digest': digest(conditions),
                'authority': 'explicit external producer; only new derived snapshots, no source edits or training'}
    new_json(root / 'prepared.json', manifest)
    template = envelope(manifest)
    template.update(conditions=conditions, conditions_digest=manifest['conditions_digest'],
                    predictions=[dict(row, theory=None, value=None, tolerance=None)
                                 for _, _, row in addresses(manifest)])
    new_json(root / 'prediction_template.json', template)
    new_json(root / 'prepare_request.json', req)
    return root, manifest


def load_prepared(root, *, device=None):
    m = load_json(root / 'prepared.json')
    lay = Layout.from_config(load_json(root / 'states/parent/config.json'))
    execution = m['conditions']['execution'] if device is None else runtime(device)
    if (m['producer'] != 'hf_kv_twins/1' or m['model_digest'] != m['states']['parent']['model_digest'] or
            m['conditions_digest'] != digest(m['conditions']) or m['condition'] != CONDITION or
            m['conditions'] != make_conditions(m['case'], lay, m['states'], execution)):
        raise ValueError('prepared state/condition identity or current execution settings differ')
    return m
