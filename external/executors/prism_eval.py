#!/usr/bin/env python3
"""Measure a frozen validation manifest with Prism and retain raw evidence."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def _emit(handle, event: str, **payload: Any) -> None:
    handle.write(json.dumps({'event': event, 'at_ms': int(time.time() * 1000), **payload}, ensure_ascii=False) + '\n')
    handle.flush()


def run(experiment_path: Path, engine_path: Path, out_dir: Path, telemetry_path: Path) -> dict[str, Any]:
    experiment = json.loads(experiment_path.read_text(encoding='utf-8'))
    if experiment.get('schema') != 'atlas.training_experiment/1':
        raise ValueError('unsupported experiment schema')
    model = Path(experiment['base_model']['path'])
    validation = Path(experiment['validation'])
    if not model.is_file() or not validation.is_file():
        raise ValueError('experiment model or validation manifest is missing')
    document = json.loads(validation.read_text(encoding='utf-8'))
    if document.get('schema') != 'atlas.bonsai.validation_manifest/1':
        raise ValueError('unsupported validation manifest schema')
    cases = document.get('cases')
    if not isinstance(cases, list) or not cases:
        raise ValueError('validation manifest contains no cases')
    inf_ctx = int(document['inf_ctx'])
    if inf_ctx <= 0:
        raise ValueError('validation inf_ctx must be positive')
    for case in cases:
        if not case.get('id') or not isinstance(case.get('prefix_ids'), list) or not isinstance(case.get('target_ids'), list):
            raise ValueError('each validation case requires id, prefix_ids, and target_ids')
        if len(case['prefix_ids']) + len(case['target_ids']) > inf_ctx:
            raise ValueError(f"validation case {case['id']} exceeds inf_ctx")

    engine_path = engine_path.resolve()
    if not engine_path.is_file():
        raise ValueError(f'engine does not exist: {engine_path}')
    out_dir.mkdir(parents=True, exist_ok=True)
    telemetry_path.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, 'LD_LIBRARY_PATH': str(engine_path.parent) + ':' + os.environ.get('LD_LIBRARY_PATH', '')}
    started = time.monotonic()
    with telemetry_path.open('w', encoding='utf-8') as telemetry:
        _emit(telemetry, 'baseline_start', experiment_id=experiment['id'], engine=str(engine_path), validation=str(validation))
        stderr_path = out_dir / 'engine.stderr.log'
        with stderr_path.open('w', encoding='utf-8') as stderr:
            proc = subprocess.Popen([
                str(engine_path), '--model', str(model), '--inf-ctx', str(inf_ctx),
                '--max-seq', '1', '--gpu-layers', '99', '--no-train',
            ], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr, text=True, env=env)

            def call(request: dict[str, Any]) -> dict[str, Any]:
                assert proc.stdin is not None and proc.stdout is not None
                proc.stdin.write(json.dumps(request, ensure_ascii=False) + '\n')
                proc.stdin.flush()
                line = proc.stdout.readline()
                if not line:
                    raise RuntimeError(f'engine closed rc={proc.poll()}; see {stderr_path}')
                reply = json.loads(line)
                if not reply.get('ok'):
                    raise RuntimeError(reply.get('error'))
                return reply

            try:
                info = call({'op': 'info'})
                _emit(telemetry, 'engine_info', info=info)
                results = []
                for case in cases:
                    row = call({
                        'op': 'score_logprobs',
                        'prefix_ids': case['prefix_ids'],
                        'target_ids': case['target_ids'],
                        'use_ref': False,
                    })
                    result = {
                        'id': case['id'],
                        'mean_nll': float(row['mean_nll']),
                        'sum_logprob': float(row['sum_logprob']),
                        'n_target_tokens': int(row['n_target_tokens']),
                        'elapsed_s': float(row['elapsed_s']),
                    }
                    results.append(result)
                    _emit(telemetry, 'validation_case', **result)
                proc.stdin.close()
                proc.wait(timeout=120)
            except BaseException:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=10)
                raise
    receipt = {
        'schema': 'atlas.training_baseline_receipt/1',
        'experiment_id': experiment['id'],
        'engine': str(engine_path),
        'engine_sha256': _sha256(engine_path),
        'model': str(model),
        'model_sha256': _sha256(model),
        'validation': str(validation),
        'validation_sha256': _sha256(validation),
        'inf_ctx': inf_ctx,
        'info': info,
        'cases': results,
        'wall_s': time.monotonic() - started,
        'telemetry': str(telemetry_path),
        'engine_stderr': str(stderr_path),
    }
    _write_json(out_dir / 'baseline-receipt.json', receipt)
    return receipt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog='prism_eval')
    parser.add_argument('--experiment', required=True)
    parser.add_argument('--engine', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--telemetry', required=True)
    args = parser.parse_args(argv)
    try:
        run(Path(args.experiment), Path(args.engine), Path(args.out), Path(args.telemetry))
    except Exception as exc:
        print(f'prism_eval: {type(exc).__name__}: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
