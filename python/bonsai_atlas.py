"""Shared transport for Bonsai worker ops: Python loads evidence, Atlas computes."""
from __future__ import annotations
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path


def invoke_component(operation, schema, payload):
    from atlas_runtime.paths import native_executable
    request = {'operation': operation, 'inputs': {'request': {'kind': 'inline', 'value': {
        'schema': schema, 'value': payload}}}}
    with tempfile.NamedTemporaryFile('w', suffix='.json', delete=False, encoding='utf-8') as handle:
        json.dump(request, handle, ensure_ascii=False)
        path = handle.name
    try:
        env = dict(os.environ)
        if not str(env.get('ATLAS_PYTHON') or '').strip():
            raise ValueError(
                'ATLAS_PYTHON 未声明：Atlas 组件调用需要一个显式给出的 Python 解释器；'
                '本传输层不回落任何本机解释器路径')
        proc = subprocess.run([native_executable(), 'component', 'invoke', path],
                              capture_output=True, text=True, env=env)
    finally:
        Path(path).unlink(missing_ok=True)
    if proc.returncode != 0:
        raise RuntimeError((proc.stdout + '\n' + proc.stderr)[-4000:])
    result = json.loads(proc.stdout)
    return result['output']['value']


def files_digest(paths):
    digest = hashlib.sha256()
    for path in paths:
        digest.update(Path(path).read_bytes())
    return 'sha256:' + digest.hexdigest()
