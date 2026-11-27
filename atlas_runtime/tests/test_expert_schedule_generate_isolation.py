"""Independent prompts must not inherit a prior prompt's decode cache."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch
from transformers import LlamaConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'python'))
import worker_op_expert_schedule_generate as worker


class TinyLayer(torch.nn.Module):
    layer_type = 'full_attention'

    def forward(self, hidden, past_key_values=None, **kwargs):
        k = hidden.unsqueeze(1)
        past_key_values.update(k, k, 0)
        return hidden


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(16, 4)
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList([TinyLayer()])
        self.config = LlamaConfig(hidden_size=4, intermediate_size=8,
            num_hidden_layers=1, num_attention_heads=1, num_key_value_heads=1,
            vocab_size=16)
        self.prefill_lengths = []

    def forward(self, input_ids, past_key_values, **kwargs):
        if input_ids.shape[1] > 1:
            self.prefill_lengths.append(past_key_values.get_seq_length())
        hidden = self.embedding(input_ids)
        for layer in self.model.layers:
            hidden = layer(hidden, past_key_values=past_key_values)
        logits = torch.zeros((*input_ids.shape, 16))
        logits[:, :, past_key_values.get_seq_length() % 16] = 1.
        return SimpleNamespace(logits=logits)


@pytest.mark.parametrize('scheduled', [False, True])
def test_generation_case_cache_isolation(tmp_path, monkeypatch, scheduled):
    model = TinyModel()
    loaded = SimpleNamespace(model=model, manifest={}, detach=lambda: None, close=lambda: None)
    adapter = SimpleNamespace(load_kwargs=lambda device: {}, load=lambda *a, **kw: loaded)
    monkeypatch.setattr(worker.AD, 'resolve', lambda spec: adapter)
    arm = {'id': 'test', 'direct_expert': 'A'}
    if scheduled:
        arm = {'id': 'test', 'sequence': [
            {'expert': 'A', 'module': 'model.layers.0', 'round': 0, 'alpha': 1.},
            {'expert': 'A', 'module': 'model.layers.0', 'round': 1, 'alpha': .25}],
            'attention_state': {'policies': {'full_attention': 'first_kv'}}}
    evidence = tmp_path / 'generated.ndjson'
    request = {'experts': [{'id': 'A', 'model': 'fixture'}], 'arms': [arm],
        'shell_expert': 'A', 'equal_shell_parameters': ['embedding.weight'],
        'layer_attributes': ['layer_type'], 'evidence_path': str(evidence),
        'cases': [{'id': name, 'input_ids': [2, 3], 'max_new_tokens': 3}
                  for name in ('first', 'second')]}
    worker.op_expert_schedule_generate(SimpleNamespace(device='cpu'), request)
    rows = [json.loads(s)['row']['generate'] for s in evidence.read_text().splitlines() if '"row"' in s]
    assert model.prefill_lengths == [0, 0]
    assert [r['cache_start_length'] for r in rows] == [0, 0]
    assert rows[0]['generated_ids'] == rows[1]['generated_ids']
