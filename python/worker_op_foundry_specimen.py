"""User-requested external Foundry producer and measurement orchestration.

prepare/run explicitly create new derived local checkpoints (never an update
of the supplied model). observe only writes evidence; read only returns bytes
or identities. No subcommand, subprocess entry point, training or download.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

from atlas_runtime.specimens.hf_kv_twins.experiment import addresses, envelope, load_prepared, prepare
from atlas_runtime.specimens.hf_kv_twins.snapshot_io import file_sha, load_json, new_json, read_snapshot

operation_description = "编排外部 Foundry 样本的产出与观测：prepare/run 新建派生的本地 checkpoint，observe 只写证据，predict 先写预测，read 只回字节与身份。"
operation_when_not = "它不会更新调用方给的那个模型，也不训练也不下载任何东西；predict 必须早于 observe 且要显式的有限非负容差，否则直接报错；read 只能读已经准备好的快照目录。"

operation_readout = False  # producer is NOT a read-only auto-executable catalog operation
operation_effect = "write"
operation_goals = [
   "编排外部 Foundry 样本的产出与观测", "派生本地 checkpoint 与证据文件", "prepare run and observe an external foundry specimen",
   "foundry producer with derived local checkpoints", "外部样本产出编排"]
operation_port_gap = "Preparing, predicting, observing and reading expose different records and file artifacts."


def _prediction(req, root, m, device):
    from atlas_runtime.specimens.hf_kv_twins.preregister import predict

    output = Path(req['prediction_out'])
    if (root / 'observation_started.json').exists() or output.exists():
        raise FileExistsError('predict must precede observation and write a new prediction file')
    tol = req.get('tolerance')
    if type(tol) not in (int, float) or not math.isfinite(tol) or tol < 0:
        raise ValueError('predict requires explicit finite nonnegative tolerance')
    doc = predict(root, m, device=device, tolerance=tol)
    allowed = {row['case_id']: row for _, _, row in addresses(m)}
    if (doc.get('observations') != [] or not doc.get('predictions') or
            any(doc.get(k) != v for k, v in envelope(m).items() if k not in ('predictions', 'observations'))):
        raise ValueError('prediction anchor has observations or invalid specimen identity')
    for row in doc['predictions']:
        address = allowed.pop(row['case_id'])
        if any(row[k] != v for k, v in address.items()):
            raise ValueError('prediction row is not bound to this prepared condition')
    if (root / 'observation_started.json').exists():
        raise RuntimeError('observation started during prediction; not publishing a pre-observation claim')
    new_json(output, doc)
    return {'prediction_path': str(output.resolve()), 'prediction_digest': file_sha(output),
            'n_predictions': len(doc['predictions']), 'cost': doc['baseline']['cost']}


def op_foundry_specimen(worker, req):
    if 'experiment_file' in req:
        if set(req) - {'op', 'version', 'experiment_file', 'interface', 'operation', 'channel', 'evidence_refs',
                       'caliber_ref', 'provenance_ref'}:
            raise ValueError('do not mix experiment_file and inline experiment fields')
        req = load_json(req['experiment_file'])
        if req.get('op') != 'foundry_specimen':
            raise ValueError('experiment_file must describe op=foundry_specimen')
    mode = req['mode']
    started = time.perf_counter()
    n_forward = 0
    if mode in ('prepare', 'run'):
        root, m = prepare(req, worker.device)
        result = {'prepared_dir': str(root), 'prepared': str(root / 'prepared.json'),
                  'prediction_template': str(root / 'prediction_template.json'),
                  'model_digest': m['model_digest'], 'conditions_digest': m['conditions_digest'],
                  'effect': 'created_new_snapshots'}
    else:
        root = Path(req['prepared_dir']).resolve(strict=True)
        m = load_prepared(root, device=worker.device if mode in ('observe', 'predict') else None)
    if mode in ('observe', 'run'):
        from atlas_runtime.specimens.hf_kv_twins.observe import observe
        out = Path(req.get('observation_out', root / 'observed')).resolve()
        if not (root / 'observation_started.json').exists():
            new_json(root / 'observation_started.json', {'model_digest': m['model_digest'], 'observation_out': str(out)})
        report = observe(worker, root, m, out)
        result = {'report': str(out / 'report.json'), 'anchor_path': str(out / 'anchor.json'),
                  'anchor': report['anchor'], 'effect': 'measurement_evidence_only'}
        n_forward = sum(s['n_forward'] for frames in report['sessions'].values() for s in frames.values())
    elif mode == 'predict':
        result = _prediction(req, root, m, worker.device)
        n_forward = result['cost']['n_forward']
    elif mode == 'read':
        arm = req['state']
        state = m['states'][arm]
        result = read_snapshot(root / 'states' / arm / 'model.safetensors', state, req['query'])
        result.update(state=arm, physical_map=state['physical_map'], actual_edits=state['edits'])
    elif mode != 'prepare':
        raise ValueError(f'unknown foundry_specimen mode {mode!r}')
    receipt = {'n_rows': 1, 'n_errors': 0, 'n_skipped': 0, 'elapsed_sec': time.perf_counter() - started,
               'model_digest': result['model_digest'] if mode == 'read' else m['model_digest'],
               'device': worker.device, 'n_forward': n_forward}
    return [{'observe': {'node': 'foundry_specimen.' + mode, 'status': 'ok', 'value': result, 'unit': 'record'}},
            {'done': receipt}]


def hint_of(req):
    return ('Use prepare (authority=create_new_snapshots), predict before observe, or read a prepared snapshot. '
            'Set --device to the prepared device; use local torch/transformers/safetensors, never download.')
