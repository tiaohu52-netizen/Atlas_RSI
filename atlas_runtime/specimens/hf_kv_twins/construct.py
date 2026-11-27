"""External, explicitly authorized snapshot writer. Never edit a source checkpoint.

Both K and V (bias included) are copied on the packed *head block* axis in
EVERY layer. All other stored tensors are copied verbatim from the parent.
"""
from __future__ import annotations

import shutil
from pathlib import Path

from .layout import BASE, Layout, integer
from .snapshot_io import file_sha, load_json, new_json, weight_identity


def _source(parent, case):
    from transformers import LlamaConfig

    local = parent.get('local_dir')
    if ('local_dir' in parent) == ('tiny_config' in parent):
        raise ValueError('parent requires exactly one of local_dir (offline) and tiny_config')
    if local is not None:
        src = Path(local).resolve(strict=True)
        config = load_json(src / 'config.json')
        if not (src / 'model.safetensors').is_file():
            raise ValueError('needs_backend: local source requires an unsharded model.safetensors')
    else:
        src = None
        integer(parent.get('seed'), 'parent.seed')
        config = parent['tiny_config']
    layout = Layout.from_config(config)
    if (config.get('norm_kind', 'rmsnorm') != 'rmsnorm' or config.get('norm_placement', 'pre') != 'pre'
            or config.get('quantization_config') or config.get('pretraining_tp', 1) != 1
            or config.get('model_type') != 'llama'):
        raise ValueError('needs_backend: only native non-quantized Llama checkpoints are constructed')
    layout.check_case(case, integer(config.get('vocab_size'), 'vocab_size', 1))
    return src, LlamaConfig.from_dict(config), layout


def _expand(weights, lay):
    out = dict(weights)
    for layer in range(lay.layers):
        for proj in ('k_proj', 'v_proj'):
            prefix = f'model.layers.{layer}.self_attn.{proj}.'
            for suffix in ('weight', 'bias'):
                key = prefix + suffix
                if suffix == 'bias' and key not in weights:
                    continue
                t = weights[key]
                tail = (lay.width,) if suffix == 'weight' else ()
                if tuple(t.shape) != (lay.groups * lay.dim, *tail):
                    raise ValueError(f'wrong physical head layout for {key}: {tuple(t.shape)}')
                blocks = t.reshape(lay.groups, lay.dim, *tail)
                out[key] = blocks.repeat_interleave(lay.heads // lay.groups, dim=0).reshape(-1, *tail)
    return out


def _edit(weights, layout, case, arm):
    import torch

    e = case['edit']
    name = f"model.layers.{case['layer']}.self_attn.v_proj.weight"
    edited = weights[name].clone()
    records = []
    col = e['input_column']
    for row in layout.edit_rows(arm, e):
        cell = edited[row, col]
        before = cell.item()
        cell.add_(e['delta'])
        if before == cell.item() or not torch.isfinite(cell).item():
            raise ValueError('requested V edit had no finite representable change in the stored dtype')
        records.append({'parameter': name, 'row': row, 'column': col, 'before': before, 'after': cell.item()})
    return dict(weights, **{name: edited}), records


def build_states(parent, case, root):
    import torch
    import transformers
    from safetensors.torch import load_file, save_file
    from transformers import LlamaForCausalLM

    src, config, lay = _source(parent, case)
    if src and (src == root or src in root.parents):
        raise ValueError('output must not be inside the source checkpoint')
    root.mkdir(parents=True, exist_ok=False)
    path = root / 'states' / 'parent'
    path.mkdir(parents=True)
    filename = 'model.safetensors'
    if src is None:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(parent['seed'])
            cfg = config.to_dict()
            config._attn_implementation = 'eager'
            model = LlamaForCausalLM(config).float().eval()
        tensors = model.state_dict()
        if config.tie_word_embeddings:
            tensors.pop('lm_head.weight')
        save_file(tensors, str(path / filename), metadata={'format': 'pt'})
        source = {'kind': 'seeded_hf_llama', 'seed': parent['seed'], 'config': cfg}
        del model, tensors
    else:
        shutil.copyfile(src / filename, path / filename)
        source = {'kind': 'local_checkpoint', 'local_dir': str(src),
                  'source_weight_digest': file_sha(src / filename), 'source_config_digest': file_sha(src / 'config.json')}
    config.save_pretrained(str(path))
    base_cfg = load_json(path / 'config.json')
    base = load_file(str(path / filename))
    # from_pretrained can initialize missing weights. Do not call such a model
    # the specified parent. Build only shape metadata for this check.
    with torch.device('meta'):
        expected = LlamaForCausalLM(config).state_dict()
    if config.tie_word_embeddings and 'lm_head.weight' not in base:
        expected.pop('lm_head.weight')
    if base.keys() != expected.keys() or any(base[k].shape != expected[k].shape for k in base):
        raise ValueError('needs_backend: stored tensors differ from the declared native Llama state_dict')
    if config.tie_word_embeddings and 'lm_head.weight' in base and not torch.equal(base['lm_head.weight'], base['model.embed_tokens.weight']):
        raise ValueError('tied lm_head and embedding bytes disagree')
    expanded = _expand(base, lay)
    states = {}
    for arm, predecessor in BASE.items():
        path = root / 'states' / arm
        is_mha = arm not in ('parent', 'shared_edit')
        edits = []
        if predecessor is not None:
            path.mkdir()
            weights = expanded if is_mha else base
            if arm != 'expanded':
                weights, edits = _edit(weights, lay, case, arm)
            save_file(weights, str(path / filename), metadata={'format': 'pt'})
            new_json(path / 'config.json', dict(base_cfg, num_key_value_heads=lay.heads if is_mha else lay.groups))
        state = {**weight_identity(path / filename), 'config_digest': file_sha(path / 'config.json'),
                 'parent_digest': states[predecessor]['model_digest'] if predecessor else None,
                 'parent_state': predecessor, 'edits': edits, 'physical_map': lay.physical_map(is_mha)}
        if arm == 'parent' and src and state['model_digest'] != source['source_weight_digest']:
            raise ValueError('source weights changed during snapshot copy')
        new_json(path / 'foundry.json', {'generator': 'hf_kv_twins/1', 'specimen_state': {
            'model_digest': state['model_digest'], 'config_digest': state['config_digest'],
            'source_kind': source['kind'], 'state': arm}})
        states[arm] = state
    source.update(torch_version=str(torch.__version__), transformers_version=transformers.__version__)
    return lay, states, source
