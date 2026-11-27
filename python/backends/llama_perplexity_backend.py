#!/usr/bin/env python3
"""Atlas exec backend for llama.cpp's bounded, last-half-window perplexity.

PY-8：本模块**没有** ``__main__`` 入口。它是 ``python/atlas_worker.py`` 唯一进程入口
发现的一个实现模块，靠 :func:`declare` 自报 ``model.perplexity``（PY-4：入口不写量名表）。
``main()`` 只保留为旧测试的薄兼容壳；生产路径是 ``op_backend`` → ``model_perplexity(request)``
→ ``atlas.backend_result/1``（Rust 侧 exec 传输经 manifest 调起 worker）。
"""
import hashlib
import json
import math
import os
from pathlib import Path
import re
import resource
import subprocess
import sys
from atlas_runtime.contract.generated import schema_id


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def model_perplexity(request):
    """worker 后端实现：一条 backend 请求 ⇒ 一条结果（不读写进程 stdio）。"""
    model = request['model']
    corpus = request['corpus']
    result = {
        'schema': schema_id("backend_result"),
        'identity': {'backend': request['backend'], 'quantity': request['quantity'],
                     'pathway': request['pathway'], 'model': model['id'], 'corpus': corpus['id']},
        'provenance': {'backend': request['backend'], 'backend_kind': 'exec', 'transport': 'exec', 'meta': {}},
        'meta': {},
    }
    try:
        params = request['params']
        ctx, batch, ubatch, threads, chunks = (int(params[k]) for k in ('context', 'batch', 'ubatch', 'threads', 'chunks'))
        memory = int(params['memory_bytes'])
        timeout = params.get('timeout_seconds')
        timeout = int(timeout) if timeout is not None else None
        if not (ctx >= 4 and batch > 0 and 0 < ubatch <= batch and threads > 0 and chunks > 0 and memory >= 0 and (timeout is None or timeout > 0)):
            raise ValueError('context/batch/ubatch/threads/chunks must be positive; memory nonnegative and timeout positive or omitted')
        device = params.get('device', 'cpu')
        if device == 'cpu':
            device_args = ['--device', 'none', '--no-op-offload', '-ngl', '0']
        elif device == 'ROCm0':
            layers = int(params['gpu_layers'])
            if layers <= 0:
                raise ValueError('gpu_layers must be positive for ROCm0')
            device_args = ['--device', 'ROCm0', '-ngl', str(layers)]
        else:
            raise ValueError('device must be cpu or ROCm0')
        executable = os.environ['ATLAS_LLAMA_PERPLEXITY']
        for p in (model['uri'], corpus['uri'], executable):
            if not Path(p).is_file():
                raise ValueError('missing file: ' + p)
        command = [executable, '-m', model['uri'], '-f', corpus['uri'], *device_args,
                   '-c', str(ctx), '-b', str(batch), '-ub', str(ubatch), '-t', str(threads), '--chunks', str(chunks)]
        logits_path = params.get('logits_path')
        if logits_path:
            if Path(logits_path).exists():
                raise ValueError('logits output already exists; choose a new path')
            command.extend(['--save-all-logits', logits_path])
        def limit():
            resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
        run = subprocess.run(command, capture_output=True, text=True, timeout=timeout,
                             preexec_fn=limit if memory else None)
        output = run.stdout + '\n' + run.stderr
        match = re.search(r'Final estimate:\s*PPL\s*=\s*([0-9.eE+-]+)\s*\+/-\s*([0-9.eE+-]+)', output)
        if run.returncode or not match:
            raise RuntimeError('llama-perplexity failed or did not report a result: ' + output[-1500:])
        value, error = map(float, match.groups())
        if not math.isfinite(value) or value <= 0 or not math.isfinite(error):
            raise ValueError('nonfinite perplexity')
        result.update(status='ok', value=value, unit='ratio')
        result['meta'] = {'reported_ppl_uncertainty': error, 'estimator': 'llama.cpp perplexity',
                          'context': ctx, 'batch': batch, 'ubatch': ubatch, 'chunks': chunks,
                          'window': 'last half of each context; llama.cpp convention',
                          'model_sha256': digest(model['uri']), 'corpus_sha256': digest(corpus['uri']),
                          'executable_sha256': digest(executable), 'output_precision': 'printed decimal',
                          'device': device, 'threads': threads, 'memory_bytes_limit': memory or None,
                          'timeout_seconds': timeout}
        if logits_path:
            result['meta']['logits_path'] = logits_path
            result['meta']['logits_sha256'] = digest(logits_path)
    except Exception as exc:
        result.update(status='error', reason=f'{type(exc).__name__}: {exc}')
    return result


def main():
    """旧测试的兼容壳：读 stdin、打印同一份结果。生产路径不经过这里。"""
    print(json.dumps(model_perplexity(json.load(sys.stdin)),
                     ensure_ascii=False, allow_nan=False))


def declare(handlers) -> None:
    """把本后端实现的量登记进 worker 的能力注册表（唯一入口靠结构发现找到它）。"""
    handlers.register('model.perplexity', model_perplexity, source='llama-ppl')
