"""Per-chapter human-ward directions with all arithmetic performed by Atlas."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from bonsai_atlas import files_digest, invoke_component

operation_description = "按章给出各层朝人写方向的对齐度，并排出章序、推荐上下半区。"
operation_when_not = "它需要成对的人写/错书捕获文件：缺配对只回 missing，方向不可辨识时回 undetermined；它不产生新捕获。"

operation_effect = 'write'
operation_ports = {'inputs': {'corpus': {'schema': 'application/json', 'required': True}}, 'output': 'application/json'}
operation_required = ['states_dir', 'output_path']
operation_goals = ['rank every chapter by human-ward direction alignment using Atlas-owned mean, norm and cosine kernels']
operation_port_gap = 'Python loads NPZ evidence and writes raw f32 matrices; Atlas computes directions, pairwise cosines and rankings.'


def _raw_matrix(path, values):
    array = np.asarray(values, dtype=np.float32, order='C')
    if array.ndim != 2:
        raise ValueError(f'expected a matrix, got {array.shape}')
    path.parent.mkdir(parents=True, exist_ok=True)
    array.tofile(path)
    return {'path': str(path), 'shape': list(array.shape), 'dtype': 'f32'}


def _atlas_mean(values):
    from atlas_runtime.ir_eval import evaluate
    return float(evaluate('train_mean', [('x', list(values), 'scalar')], out_unit='scalar'))


def compute(states_dir, output_path):
    directory = Path(states_dir)
    output = Path(output_path)
    raw_dir = output.parent / (output.stem + '-raw')
    chapters = []
    captures = {}
    source_files = []
    for human_path in sorted(directory.glob('ch*-human.npz')):
        chapter = int(human_path.stem[2:4])
        wrong_path = directory / f'ch{chapter:02d}-wrong.npz'
        if not wrong_path.is_file():
            continue
        human = np.load(human_path, allow_pickle=True)
        wrong = np.load(wrong_path, allow_pickle=True)
        layers = [int(value) for value in human['layers']]
        h = human['states'].reshape(len(human['states']), len(layers), -1)
        w = wrong['states'].reshape(len(wrong['states']), len(layers), -1)
        if h.shape[2] != w.shape[2]:
            raise ValueError(f'chapter {chapter} human/wrong feature widths differ')
        chapters.append(chapter)
        captures[chapter] = (h, w)
        source_files.extend([human_path, wrong_path])
    if not captures:
        return {'status': 'missing', 'reason': 'no human/wrong capture pairs found'}
    source_digest = files_digest(source_files)
    per_layer = {}
    alignments = {chapter: [] for chapter in chapters}
    receipts = []
    for layer_index, layer in enumerate(layers):
        groups = []
        for chapter in chapters:
            h, w = captures[chapter]
            groups.append({
                'id': f'ch{chapter:02d}',
                'human': _raw_matrix(raw_dir / f'ch{chapter:02d}-L{layer}-human.f32', h[:, layer_index, :]),
                'wrong': _raw_matrix(raw_dir / f'ch{chapter:02d}-L{layer}-wrong.f32', w[:, layer_index, :]),
            })
        result = invoke_component('train.direction_map', 'atlas.train_direction_map_request/1', {
            'groups': groups,
            'estimator': 'mean_wrong_minus_human',
            'unit': 'state_delta',
        })
        if result.get('status') != 'ready':
            return {'status': result.get('status', 'undetermined'),
                    'reason': result.get('reason', 'direction map is not identifiable'),
                    'layer': layer}
        by_id = {row['id']: row['value'] for row in result['alignments'] if row.get('status') == 'ready'}
        for chapter in chapters:
            alignments[chapter].append(by_id[f'ch{chapter:02d}'])
        per_layer[str(layer)] = {
            'pairwise_cosine_mean': result['pairwise_cosine_mean'],
            'pairwise_cosine_min': result['pairwise_cosine_min'],
            'alignment_to_mean': {chapter: by_id[f'ch{chapter:02d}'] for chapter in chapters},
        }
        receipts.append(result.get('receipt'))
    combined = {chapter: _atlas_mean(values) for chapter, values in alignments.items()}
    ranked = invoke_component('train.rank_directions', 'atlas.train_rank_directions_request/1', {
        'items': [{'id': f'ch{chapter:02d}', 'value': {'value': combined[chapter]}} for chapter in chapters],
        'split_half': True,
    })
    if ranked.get('status') != 'ready':
        return {'status': ranked.get('status', 'undetermined'),
                'reason': ranked.get('reason', 'direction ranking is not identifiable')}
    ranking = [{'chapter': int(item['id'][2:]), 'alignment': item['value']} for item in ranked['ranking']]
    return {
        'status': 'ready',
        'chapters': chapters,
        'layers': layers,
        'per_layer': per_layer,
        'ranking': ranking,
        'recommended_top_half': sorted(int(item[2:]) for item in ranked['top_half']),
        'recommended_bottom_half': sorted(int(item[2:]) for item in ranked['bottom_half']),
        'source_digest': source_digest,
        'atlas_receipts': receipts + [ranked.get('receipt')],
    }


def op_bonsai_book_directions(worker, req, emit_observation=None):
    payload = req.get('request', req)
    result = compute(payload['states_dir'], payload['output_path'])
    Path(payload['output_path']).write_text(json.dumps(result, indent=1) + '\n')
    return [{'done': {'output': {'schema': 'application/json', 'value': {key: result[key] for key in ('status', 'chapters', 'layers', 'ranking', 'recommended_top_half') if key in result}},
                      'signal_artifact': payload['output_path'], 'device': 'cpu', 'n_forward': 0}}]


if __name__ == '__main__':
    import sys
    print(json.dumps(compute(sys.argv[1], sys.argv[2]), indent=1)[:2000])
