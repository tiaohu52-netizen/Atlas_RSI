"""Compare two rollout arms through Atlas paired inference; Python only loads evidence."""
from __future__ import annotations
import json
from pathlib import Path
from bonsai_atlas import files_digest, invoke_component

operation_description = "用 Atlas 自有的配对自助法与置换检验，比较两个 rollout 臂的信号差。"
operation_when_not = "两臂的 episode id 必须一一配对，否则只回 missing；它要两个已测好的 signal 文件，不自己跑 rollout。"

operation_effect = 'read'
operation_ports = {'inputs': {'corpus': {'schema': 'application/json', 'required': True}}, 'output': 'application/json'}
operation_required = ['a_signal', 'b_signal', 'a_episodes', 'b_episodes', 'bootstrap', 'output_path']
operation_goals = ['compare two chapter arms with Atlas-owned paired bootstrap and permutation inference']
operation_port_gap = 'Consumes two signal artifacts and returns the Atlas paired difference, interval and permutation p.'


def load(path, episodes):
    data = json.loads(Path(path).read_text())
    rows = {candidate['episode']: candidate for candidate in data['candidates']}
    return {episode: rows[episode]['signal'] for episode in episodes}


def compute(a_path, b_path, a_eps, b_eps, n_boot, seed=20261201, permutations=None):
    a = load(a_path, a_eps)
    b = load(b_path, b_eps)
    if set(a) != set(b):
        missing = sorted(set(a) ^ set(b))
        return {'status': 'missing', 'reason': 'paired episode ids differ', 'gaps': missing}
    source_a = {'source': f'bonsai:{Path(a_path).name}', 'digest': files_digest([a_path])}
    source_b = {'source': f'bonsai:{Path(b_path).name}', 'digest': files_digest([b_path])}
    observations = [
        {'id': episode,
         'baseline': {'value': float(a[episode]), 'source': source_a},
         'arm': {'value': float(b[episode]), 'source': source_b}}
        for episode in a_eps
    ]
    result = invoke_component('train.paired_inference', 'atlas.train_paired_inference_request/1', {
        'observations': observations,
        'confidence_level': 0.95,
        'bootstrap_resamples': int(n_boot),
        'permutations': int(permutations if permutations is not None else n_boot),
        'seed': int(seed),
        'estimator': 'mean_difference',
    })
    result['arm_a'] = {'episodes': list(a_eps), 'signals': a}
    result['arm_b'] = {'episodes': list(b_eps), 'signals': b}
    result['bootstrap_samples'] = int(n_boot)
    return result


def op_bonsai_arm_compare(worker, req, emit_observation=None):
    payload = req.get('request', req)
    result = compute(payload['a_signal'], payload['b_signal'], payload['a_episodes'],
                     payload['b_episodes'], int(payload['bootstrap']),
                     int(payload.get('seed', 20261201)), payload.get('permutations'))
    Path(payload['output_path']).write_text(json.dumps(result, indent=1) + '\n')
    return [{'done': {'output': {'schema': 'application/json', 'value': result},
                      'signal_artifact': payload['output_path'], 'device': 'cpu', 'n_forward': 0}}]


if __name__ == '__main__':
    import sys
    print(json.dumps(compute(sys.argv[1], sys.argv[2], sys.argv[3].split(','),
                             sys.argv[4].split(','), int(sys.argv[5])), indent=1))
