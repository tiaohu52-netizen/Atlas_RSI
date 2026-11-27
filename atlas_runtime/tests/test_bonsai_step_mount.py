from types import SimpleNamespace

import pytest
import torch

from atlas_runtime.adapters import ternary_gguf as adapter


def test_step_mount_is_attached_and_base_is_not(monkeypatch):
    models = []
    mounts = []

    def load_model():
        model = torch.nn.Linear(2, 2)
        models.append(model)
        return model, None

    monkeypatch.setattr(adapter, '_engine_loader', lambda: SimpleNamespace(load_model=load_model))
    monkeypatch.setattr(adapter, '_load_on_device', lambda loader, device: loader.load_model()[0])
    monkeypatch.setattr(adapter.paths, 'ckpt_path', lambda step: 'checkpoint')
    monkeypatch.setattr(adapter.TernaryGGUFAdapter, 'patch', lambda self, model: {})
    monkeypatch.setattr(adapter.TernaryGGUFAdapter, 'row_source', lambda self: None)
    monkeypatch.setattr('atlas_runtime.declaration.declare', lambda *args, **kwargs: {})
    monkeypatch.setattr(adapter, 'mount_lora', lambda model, step, device: mounts.append((model, step, device)) or (object() if step else None))

    implementation = adapter.TernaryGGUFAdapter()
    base = implementation.load('bonsai2:0', device='cuda')
    changed = implementation.load('bonsai2:2000', device='cuda')
    assert mounts == [(models[0], 0, 'cuda'), (models[1], 2000, 'cuda')]
    assert not hasattr(base.model, '_atlas_lora_mount')
    assert changed.model._atlas_lora_mount is not None
    assert changed.meta['step'] == 2000


def test_unsupported_device_and_negative_step_fail_before_loading(monkeypatch):
    monkeypatch.setattr(adapter, '_engine_loader', lambda: pytest.fail('unexpected model load'))
    with pytest.raises(ValueError, match='cuda'):
        adapter.TernaryGGUFAdapter().load('bonsai2:0', device='cpu')
    with pytest.raises(ValueError, match='非负'):
        adapter.TernaryGGUFAdapter().load('bonsai2:-1', device='cuda')


def test_indexed_device_reaches_loader_and_misplaced_weights_are_detected(monkeypatch):
    from contextlib import nullcontext
    chosen = []
    def context(device):
        chosen.append(device)
        return nullcontext()
    monkeypatch.setattr(torch.cuda, 'device', context)
    param = SimpleNamespace(device=torch.device('cuda:3'))
    model = SimpleNamespace(parameters=lambda: [param])
    def load_model(device):
        assert device == 'cuda:3'
        return model, None
    loader = SimpleNamespace(load_model=load_model)
    assert adapter._load_on_device(loader, 'cuda:3') is model
    assert chosen == [torch.device('cuda:3')]
    param.device = torch.device('cuda:0')
    with pytest.raises(ValueError, match="requested cuda:3"):
        adapter._load_on_device(loader, 'cuda:3')


def test_real_hook_changes_output_and_rolls_back_on_error(tmp_path, monkeypatch):
    model = torch.nn.Sequential(torch.nn.Linear(2, 2, bias=False, dtype=torch.bfloat16))
    checkpoint = tmp_path / 'lora.pt'
    payload = {'lora_names': ['0'], 'args': {'rank': 2},
               'lora': {'0.A': torch.eye(2), '0.B': torch.eye(2)}}
    torch.save(payload, checkpoint)
    monkeypatch.setattr(adapter.paths, 'ckpt_path', lambda step: checkpoint)
    x = torch.ones(1, 2, dtype=torch.bfloat16)
    baseline = model(x).detach().clone()
    mounted = adapter.MountedLoRA(model, 2000, device='cpu')
    assert torch.equal(model(x), baseline + x)
    mounted.remove()
    assert torch.equal(model(x), baseline)
    payload['lora_names'].append('absent')
    payload['lora']['absent.A'] = torch.eye(2)
    payload['lora']['absent.B'] = torch.eye(2)
    torch.save(payload, checkpoint)
    with pytest.raises(KeyError):
        adapter.MountedLoRA(model, 2000, device='cpu')
    assert torch.equal(model(x), baseline)
