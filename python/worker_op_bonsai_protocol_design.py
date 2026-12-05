"""Protocol parameters computed by Atlas from measured chapter signals."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

from bonsai_atlas import invoke_component

operation_description = "从已测的章级信号反推：做一次章级比较需要多少章、多少 episode，并可按方向排序选出训练章。"
operation_when_not = "它只吃已测好的 signal 文件：少于三章均值或方差不可辨识时只会回 missing/undetermined，不会替你补一个方差默认值。它经 bonsai_atlas 调 Atlas 组件，需要显式声明的 ATLAS_PYTHON；未声明时直接报错，不回落本机解释器路径。"

operation_effect = 'write'
operation_ports = {'inputs': {'corpus': {'schema': 'application/json', 'required': True}}, 'output': 'application/json'}
operation_required = ['signal_files', 'episodes', 'directions', 'mde_list', 'power', 'alpha', 'output_path']
operation_goals = ['derive the number of chapters and episodes a chapter-level comparison needs from measured variance in Atlas']
operation_port_gap = 'Python loads measured signal files; Atlas computes chapter means, variance, paired sample size and selected chapter set.'


def _invoke_component(operation, schema, payload):
    """Atlas 组件调用的唯一传输实现是 bonsai_atlas.invoke_component（本模块不再自带一份）。"""
    return invoke_component(operation, schema, payload)


def _atlas_mean(values):
    from atlas_runtime.ir_eval import evaluate
    return float(evaluate('train_mean', [('x', list(values), 'scalar')], out_unit='scalar'))


def _signal_digest(signal_files):
    digest = hashlib.sha256()
    for path in signal_files:
        digest.update(Path(path).read_bytes())
    return 'sha256:' + digest.hexdigest()


def compute(signal_files, episodes, directions_path, mde_list, power, alpha, k):
    per_ch = {}
    for path in signal_files:
        data = json.loads(Path(path).read_text())
        rows = {candidate['episode']: candidate for candidate in data['candidates']}
        for episode in episodes:
            if episode not in rows:
                continue
            stem = episode.rsplit('-', 1)[-1]
            per_ch.setdefault(stem, []).append(rows[episode]['signal'])
    if not per_ch:
        return {'status': 'missing', 'reason': 'no measured chapter signals were supplied'}
    if len(per_ch) < 3:
        return {'status': 'missing', 'reason': 'at least three measured chapter means are required; no variance default is permitted', 'measured': {'chapters_observed': len(per_ch), 'episodes_per_chapter': len(next(iter(per_ch.values())))}}
    means = {chapter: _atlas_mean(values) for chapter, values in per_ch.items()}
    source = {'source': 'bonsai:chapter-means', 'digest': _signal_digest(signal_files)}
    effects = _invoke_component('train.chapter_effects', 'atlas.train_chapter_effects_request/1', {
        'chapters': [
            {'id': chapter,
             'baseline': {'value': value, 'source': source},
             'arm': {'value': 0.0, 'source': source}}
            for chapter, value in sorted(means.items())
        ],
        'estimator': 'paired_cohens_dz',
        'unit': 'scalar',
    })
    if effects.get('status') != 'ready':
        return {'status': effects.get('status', 'undetermined'),
                'reason': effects.get('reason', 'chapter variance is not identifiable'),
                'measured': {'chapters_observed': len(per_ch),
                             'episodes_per_chapter': len(next(iter(per_ch.values())))}}
    sd_chapter = effects['sd_delta']
    required = {}
    for mde in mde_list:
        result = _invoke_component('train.paired_sample_size', 'atlas.train_paired_sample_size_request/1', {
            'sd_chapter': {'value': sd_chapter, 'source': source},
            'mde': float(mde),
            'power': float(power),
            'alpha': float(alpha),
            'estimator': 'normal_approximation_paired',
            'alternative': 'two_sided',
        })
        if result.get('status') != 'ready':
            return {'status': result.get('status', 'undetermined'),
                    'reason': result.get('reason', 'sample size is not identifiable'),
                    'measured': {'chapters_observed': len(per_ch),
                                 'sd_chapter_mean': sd_chapter,
                                 'episodes_per_chapter': len(next(iter(per_ch.values())))}}
        required[str(mde)] = int(result['n_pairs'])
    directions = json.loads(Path(directions_path).read_text()) if directions_path else None
    selected = None
    if directions and required:
        take = required[str(mde_list[0])]
        ranked = _invoke_component('train.rank_directions', 'atlas.train_rank_directions_request/1', {
            'items': [{'id': str(row['chapter']), 'value': {'value': row['alignment']}}
                      for row in directions['ranking']],
            'select': take,
        })
        if ranked.get('status') != 'ready':
            return {'status': ranked.get('status', 'missing'),
                    'reason': ranked.get('reason', 'chapter selection is not identifiable'),
                    'measured': {'chapters_observed': len(per_ch), 'sd_chapter_mean': sd_chapter,
                                 'episodes_per_chapter': len(next(iter(per_ch.values())))},
                    'required_chapters': required}
        by_id = {str(row['chapter']): row['chapter'] for row in directions['ranking']}
        selected = [by_id[item] for item in ranked['selected']]
    return {
        'status': 'ready',
        'measured': {'chapters_observed': len(per_ch),
                     'sd_chapter_mean': sd_chapter,
                     'episodes_per_chapter': len(next(iter(per_ch.values())))},
        'required_chapters': required,
        'alpha': float(alpha),
        'power': float(power),
        'selected_training_chapters': selected,
        'rollouts': None if selected is None else {'chapters': len(selected), 'k': int(k), 'episodes': len(selected) * int(k)},
        'atlas_receipts': {'chapter_effects': effects.get('receipt')},
    }


def op_bonsai_protocol_design(worker, req, emit_observation=None):
    payload = req.get('request', req)
    result = compute(payload['signal_files'], payload['episodes'], payload.get('directions'),
                     [float(value) for value in payload['mde_list']], float(payload['power']),
                     float(payload['alpha']), int(payload['k']))
    Path(payload['output_path']).write_text(json.dumps(result, indent=1) + '\n')
    return [{'done': {'output': {'schema': 'application/json', 'value': result},
                      'signal_artifact': payload['output_path'], 'device': 'cpu', 'n_forward': 0}}]


if __name__ == '__main__':
    import sys
    print(json.dumps(compute([sys.argv[1]], sys.argv[2].split(','), sys.argv[3],
                             [0.02, 0.03, 0.04], 0.8, 0.05, 4), indent=1))
