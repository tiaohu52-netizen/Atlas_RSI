"""What a rank-limited update can reach, from captures alone: needed displacement, cross-chapter alignment, rank adequacy."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from worker_inputs import required_int, required_list, required_number, required_text

def load(chapter, kind, states):
    z = np.load(Path(states) / f'ch{chapter:02d}-{kind}-conditioned.npz', allow_pickle=True)
    layers = [int(x) for x in z['layers']]
    return z['states'].reshape(len(z['states']), len(layers), -1).astype(np.float64), layers

def unit(v):
    n = np.linalg.norm(v)
    return v / n if n else v

def compute(rank, lr, modules, states, chapters):
    _, LAYERS = load(chapters[0], 'human', states)
    energy = {str(k): [] for k in (8, 16, 32, 64)}
    energy_layer = {str(l): {str(k): [] for k in (8, 16, 32, 64)} for l in LAYERS}
    needed = {str(l): [] for l in LAYERS}
    dirs = {str(l): [] for l in LAYERS}
    spectrum = {str(l): [] for l in LAYERS}
    for c in chapters:
        (H, _), (G, _) = load(c, 'human', states), load(c, 'generated', states)
        for li, layer in enumerate(LAYERS):
            h, g = H[:, li, :], G[:, li, :]
            d = unit(h.mean(0) - g.mean(0))
            dirs[str(layer)].append(d)
            needed[str(layer)].append(float(np.linalg.norm(h.mean(0) - g.mean(0)) / np.linalg.norm(h.mean(0))))
            X = np.concatenate([h, g], 0)
            Xc = X - X.mean(0)
            _, s, vt = np.linalg.svd(Xc, full_matrices=False)
            spectrum[str(layer)].append(float((s[:rank] ** 2).sum() / (s ** 2).sum()))
            for k in energy:
                proj = vt[:int(k)] @ d
                energy[k].append(float((proj ** 2).sum()))
                energy_layer[str(layer)][k].append(float((proj ** 2).sum()))
    alignment = {}
    for layer in LAYERS:
        D = np.stack(dirs[str(layer)])
        cos = D @ D.T
        iu = np.triu_indices(len(chapters), 1)
        loo = [float(np.mean([cos[i, j] for j in range(len(chapters)) if j != i])) for i in range(len(chapters))]
        alignment[str(layer)] = {'pairwise_cosine_mean': float(cos[iu].mean()),
                                 'pairwise_cosine_min': float(cos[iu].min()),
                                 'leave_one_out_mean': float(np.mean(loo))}
    capacity = {}
    for layer in LAYERS:
        per_module = {}
        for name, d_in, d_out in modules:
            params = rank * (d_in + d_out)
            dw = lr * np.sqrt(params)
            per_module[name] = {'params': params, 'delta_w_frobenius_bound': float(dw)}
        capacity[str(layer)] = per_module
    n = len(chapters)
    summary = {
        'rank': rank, 'lr': lr, 'chapters': list(chapters), 'layers': LAYERS,
        'needed_relative_displacement': {k: {'mean': float(np.mean(v)), 'min': float(np.min(v)), 'max': float(np.max(v))} for k, v in needed.items()},
        'direction_alignment': alignment,
        'rank_energy_captured': {k: {'mean': float(np.mean(v)), 'min': float(np.min(v))} for k, v in energy.items()},
        'direction_energy_by_layer': {l: {k: {'mean': float(np.mean(v)), 'min': float(np.min(v))} for k, v in e.items()} for l, e in energy_layer.items()},
        'top_rank_spectrum_share': {k: {'mean': float(np.mean(v)), 'min': float(np.min(v))} for k, v in spectrum.items()},
        'capacity_per_step': capacity,
    }
    return summary

operation_description = "从冻结的逐章人写/生成状态捕获里，估算秩受限的适配器能把一章推向人写参照多远：需要位移、跨章方向一致性与秩充分性。"
operation_when_not = "它只吃既有捕获、不做前向也不做训练：没有那套逐章状态捕获时不要用；它给的是容量估计，不是更新后的结果。states、chapters、modules、rank、lr 必须显式给出——缺任何一项都直接报错，不回落本机目录、章表或模型形状。"

operation_effect = 'write'
operation_ports = {'inputs': {'corpus': {'schema': 'application/json', 'required': True}}, 'output': 'application/json'}
operation_required = ['states', 'chapters', 'modules', 'rank', 'lr', 'output_path']
operation_goals = ['estimate whether a rank-limited adapter can move a chapter toward its human reference, from frozen captures alone']
operation_port_gap = 'Consumes per-chapter human and generated sentence states; returns needed displacement, cross-chapter direction alignment and rank adequacy.'

def op_bonsai_adapter_capacity(worker, req, emit_observation=None):
    payload = req.get('request', req)
    states = required_text(payload, 'states', '逐章人写/生成状态捕获所在目录')
    chapters = [int(chapter) for chapter in required_list(payload, 'chapters', '参与估计的章号')]
    modules = [tuple(module) for module in required_list(payload, 'modules', '[[名称, d_in, d_out], ...] 的秩受限模块形状')]
    rank = required_int(payload, 'rank', '秩')
    lr = required_number(payload, 'lr', '学习率')
    output_path = required_text(payload, 'output_path', '估计结果落盘路径')
    result = compute(rank, lr, modules, states, chapters)
    Path(output_path).write_text(json.dumps(result, indent=1) + '\n')
    return [{'done': {'output': {'schema': 'application/json', 'value': result},
                      'signal_artifact': output_path, 'device': 'cpu', 'n_forward': 0}}]


if __name__ == '__main__':
    import sys
    if len(sys.argv) != 6:
        raise SystemExit('用法: python worker_op_bonsai_adapter_capacity.py <states_dir> <chapters_csv> <modules_json> <rank> <lr>')
    print(json.dumps(compute(int(sys.argv[4]), float(sys.argv[5]), [tuple(m) for m in json.loads(sys.argv[3])],
                             sys.argv[1], [int(x) for x in sys.argv[2].split(',')]), indent=1))
