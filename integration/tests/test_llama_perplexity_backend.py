import importlib.util
import io
import json
from pathlib import Path
from types import SimpleNamespace


def test_backend_parses_result_and_preserves_cpu_caliber(tmp_path, monkeypatch, capsys):
    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location('llama_ppl_backend', root / 'python/backends/llama_perplexity_backend.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    files = [tmp_path / name for name in ('model.gguf', 'corpus.txt', 'llama-perplexity')]
    for path in files:
        path.write_bytes(path.name.encode())
    request = {'backend': 'llama', 'quantity': 'model.perplexity', 'pathway': 'llama.cpp',
               'model': {'id': 'm', 'uri': str(files[0])}, 'corpus': {'id': 'c', 'uri': str(files[1])},
               'params': {'context': 16, 'batch': 16, 'ubatch': 8, 'threads': 2, 'chunks': 1,
                          'memory_bytes': 1000000, 'timeout_seconds': 10}}
    monkeypatch.setenv('ATLAS_LLAMA_PERPLEXITY', str(files[2]))
    monkeypatch.setattr(module.sys, 'stdin', io.StringIO(json.dumps(request)))
    def run(command, **kwargs):
        assert '--device' in command and 'none' in command and '--no-op-offload' in command
        return SimpleNamespace(returncode=0, stdout='', stderr='Final estimate: PPL = 4.5 +/- 0.2')
    monkeypatch.setattr(module.subprocess, 'run', run)
    module.main()
    result = json.loads(capsys.readouterr().out)
    assert result['status'] == 'ok' and result['value'] == 4.5
    assert result['meta']['reported_ppl_uncertainty'] == 0.2
    assert result['meta']['window'].startswith('last half')


def test_backend_rejects_missing_final_estimate(tmp_path, monkeypatch, capsys):
    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location('llama_ppl_backend2', root / 'python/backends/llama_perplexity_backend.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    file = tmp_path / 'file'
    file.write_text('fixture')
    request = {'backend': 'llama', 'quantity': 'model.perplexity', 'pathway': 'llama.cpp',
               'model': {'id': 'm', 'uri': str(file)}, 'corpus': {'id': 'c', 'uri': str(file)},
               'params': {'context': 16, 'batch': 16, 'ubatch': 8, 'threads': 2, 'chunks': 1,
                          'memory_bytes': 1000000, 'timeout_seconds': 10}}
    monkeypatch.setenv('ATLAS_LLAMA_PERPLEXITY', str(file))
    monkeypatch.setattr(module.sys, 'stdin', io.StringIO(json.dumps(request)))
    monkeypatch.setattr(module.subprocess, 'run', lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout='', stderr='no estimate'))
    module.main()
    result = json.loads(capsys.readouterr().out)
    assert result['status'] == 'error' and 'value' not in result
