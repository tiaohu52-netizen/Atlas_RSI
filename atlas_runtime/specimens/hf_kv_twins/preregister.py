"""Pre-observation forecast for a prepared HF GQA specimen (no child checkpoint reads).

The selected V weight cannot change its own input or the same layer's Q/K in a
full causal forward. Block expansion preserves K/V mathematically. At the named
component of o_proj's *input*, only the queries bound to a written physical row
therefore receive delta_stored * dot(alpha_h, x[:, column]). This is a numerical
prediction under the caller's absolute tolerance, not a downstream logit oracle.
"""
from __future__ import annotations

from contextlib import ExitStack
import json
import math
from pathlib import Path
from time import perf_counter_ns

from .experiment import addresses, envelope, make_conditions, runtime
from .layout import BASE, Layout, digest
from .snapshot_io import load_json, sha


_COORDINATE = ('case_id', 'target', 'model_digest', 'conditions_digest')
_THEORY = 'fixed_qk_stored_v_binding_transport/1'


def _fixed_file(path):
    # Never follow a prepared filename (or its parent directory) into another state.
    if path.resolve(strict=True) != path:
        raise ValueError(f'prepared input must not redirect to another file: {path}')
    return path


def _public_template(root, manifest):
    template = load_json(_fixed_file(root / 'prediction_template.json'))
    if template.get('observations') != []:
        raise ValueError('expected a blank prepare template, not observations')
    if (any(template.get(k) != v for k, v in envelope(manifest).items()
            if k not in ('predictions', 'observations')) or
            template.get('conditions') != manifest['conditions'] or
            template.get('conditions_digest') != manifest['conditions_digest'] or
            digest(manifest['conditions']) != manifest['conditions_digest']):
        raise ValueError('prepare template identity does not match manifest')
    expected = {row['case_id']: row for _, _, row in addresses(manifest)}
    for row in template['predictions']:
        if any(row.get(k) is not None for k in ('value', 'theory', 'tolerance')):
            raise ValueError('expected blank prediction template, not prefilled predictions')
        if {k: row.get(k) for k in _COORDINATE} != expected.pop(row.get('case_id'), None):
            raise ValueError('duplicate or mismatched prepare template coordinate')
    if expected:
        raise ValueError('missing prepare template coordinates')
    return template


def _head_deltas(layout, edit, x_column, alpha, delta_stored):
    """Pure calculation; routing is by packed physical [KV head, V component] row."""
    response = [delta_stored * math.fsum(a * x for a, x in zip(row, x_column, strict=True))
                for row in alpha]
    if len(response) != layout.heads or not all(map(math.isfinite, response)):
        raise ValueError('missing or nonfinite attention-weighted head response')
    deltas = {}
    for arm in BASE:
        if arm == 'parent':
            continue
        written = set() if arm == 'expanded' else set(layout.edit_rows(arm, edit))
        routing = layout.head_map(expanded=arm != 'shared_edit')
        deltas[arm] = [response[q] if kv * layout.dim + edit['v_component'] in written else 0.0
                       for q, kv in enumerate(routing)]
    return deltas


def _stored_edit(weights, layout, case):
    import torch

    e = case['edit']
    name = f"model.layers.{case['layer']}.self_attn.v_proj.weight"
    v = weights.get(name)
    if v is None or tuple(v.shape) != (layout.groups * layout.dim, layout.width) or not v.is_floating_point():
        raise ValueError(f'needs_backend: missing or incompatible stored V projection {name}')
    row, = layout.edit_rows('shared_edit', e)
    before = v[row, e['input_column']]
    # Out-of-place scalar arithmetic in checkpoint dtype, before the forward's FP32 cast.
    # No weight (even the parent in memory) is ever edited. Do not consult child edit records.
    after = before.add(e['delta'])
    step = after.item() - before.item()
    if not math.isfinite(step) or step == 0:
        raise ValueError('requested edit has no finite nonzero step in stored V dtype')
    if after.to(torch.float32).item() - before.to(torch.float32).item() != step:
        raise ValueError('needs_backend: float32 load does not preserve the stored V step')
    return dict(parameter=name, row=row, column=e['input_column'], dtype=str(v.dtype),
                before=before.item(), predicted_after=after.item(), requested_delta=e['delta'], delta_stored=step)


def _load_parent(root, m, device):
    import torch
    from safetensors.torch import load
    from transformers import LlamaConfig, LlamaForCausalLM

    parent = root / 'states' / 'parent'
    state = m['states']['parent']
    cfg_raw = _fixed_file(parent / 'config.json').read_bytes()
    if sha(cfg_raw) != state['config_digest'] or state['model_digest'] != m['model_digest']:
        raise ValueError('prepared parent config or model digest mismatch')
    doc = json.loads(cfg_raw)
    layout = Layout.from_config(doc)
    layout.check_case(m['case'], doc['vocab_size'])
    if make_conditions(m['case'], layout, m['states'], runtime(device)) != m['conditions']:
        raise ValueError('parent geometry, case or current execution differs from prepared conditions')
    if (doc.get('norm_kind', 'rmsnorm') != 'rmsnorm' or doc.get('norm_placement', 'pre') != 'pre'
            or doc.get('quantization_config') or doc.get('pretraining_tp', 1) != 1):
        raise ValueError('needs_backend: non-native Llama projections or normalization')

    # Decode the exact bytes we hash, not an HF directory (no discovery of shards,
    # adapters, remote code or model sidecars). Byte accounting is not physical I/O.
    payload = _fixed_file(parent / 'model.safetensors').read_bytes()
    nbytes = len(payload)
    if sha(payload) != m['model_digest']:
        raise ValueError('prepared parent weight SHA-256 digest mismatch')
    weights = load(payload)
    del payload
    stored = _stored_edit(weights, layout, m['case'])
    cfg = LlamaConfig.from_dict(doc)
    cfg._attn_implementation = 'eager'
    if cfg.tie_word_embeddings:
        embed = weights['model.embed_tokens.weight']
        if 'lm_head.weight' in weights and not torch.equal(embed, weights['lm_head.weight']):
            raise ValueError('parent declares tied embeddings but stored weights differ')
        weights['lm_head.weight'] = embed
    with torch.random.fork_rng(devices=[]):
        model = LlamaForCausalLM(cfg).float()
    # No silent random initialization for a missing key. The observed worker also
    # uses float32 inference, including for BF16/FP16 *stored* parent checkpoints.
    model.load_state_dict(weights, strict=True)
    return (model.requires_grad_(False).to(device).eval(), layout, stored,
            {'parent_config_bytes': len(cfg_raw), 'parent_weight_bytes': nbytes})


def _baseline(model, layout, case, device):
    import torch

    layer, position, component = case['layer'], case['position'], case['edit']['v_component']
    ids = torch.tensor([case['input_ids']], dtype=torch.long, device=device)
    pos = torch.tensor([case['position_ids']], dtype=torch.long, device=device)
    mask = case.get('attention_mask', [1] * ids.shape[1])  # layout.check_case verifies the prepared mask
    n = ids.shape[1]
    attn = model.model.layers[layer].self_attn
    captured = {}

    def capture(name, width):
        def before(_module, args):
            if name in captured or not args or tuple(args[0].shape) != (1, n, width):
                raise ValueError(f'needs_backend: expected one unbatched-sequence read from {name}')
            v = args[0][0]
            if name == 'o_proj':
                v = v[position].reshape(layout.heads, layout.dim)[:, component]
            captured[name] = v.detach().clone()
        return before

    start = perf_counter_ns()
    with torch.inference_mode(), ExitStack() as stack:
        for name, width in [('v_proj', layout.width), ('o_proj', layout.heads * layout.dim)]:
            hook = getattr(attn, name).register_forward_pre_hook(capture(name, width))
            stack.callback(hook.remove)
        result = model(input_ids=ids, position_ids=pos, attention_mask=torch.tensor([mask], device=device),
                       output_attentions=True, use_cache=False, return_dict=True)
    attention = getattr(result, 'attentions', None)
    if (attention is None or len(attention) != layout.layers or attention[layer] is None
            or tuple(attention[layer].shape) != (1, layout.heads, n, n)):
        raise ValueError('needs_backend: missing per-query causal attention probabilities at the selected layer')
    if captured.keys() != {'v_proj', 'o_proj'}:
        raise ValueError('needs_backend: selected parent v_proj or o_proj did not run')
    alpha = attention[layer][0, :, position, :].detach().cpu()
    if (not alpha.is_floating_point() or not (alpha >= 0).all() or not (alpha <= 1).all()
            or alpha[:, position + 1:].any() or alpha[:, [not x for x in mask]].any()
            or ((alpha.double().sum(dim=-1) - 1).abs() > n * torch.finfo(alpha.dtype).eps).any()):
        raise ValueError('needs_backend: returned attention is not a normalized, causally masked probability row')
    if not all(torch.isfinite(v).all() for v in captured.values()):
        raise ValueError('missing: nonfinite parent projection input')
    return dict(v_proj_input=captured['v_proj'].cpu().tolist(), attention_probabilities=alpha.tolist(),
                o_proj_input_component=captured['o_proj'].cpu().tolist(), layer=layer, position=position,
                input_ids=case['input_ids'], position_ids=case['position_ids'], attention_mask=mask,
                v_component=component, input_column=case['edit']['input_column'],
                logical_query_to_parent_kv=layout.head_map(False),
                frame='one full uncached eager eval forward; batch 0; float32; model causal mask',
                v_proj_input_source=f'model.layers.{layer}.self_attn.v_proj input[0][batch=0, :, :]',
                attention_source=f'output.attentions[{layer}][0, :, {position}, :]',
                o_proj_input_source=f'model.layers.{layer}.self_attn.o_proj input[0][0, {position}, h*head_dim+{component}]',
                cost={'n_forward': 1, 'child_forwards': 0, 'baseline_elapsed_ns': perf_counter_ns() - start})


def predict(prepared_dir: Path, manifest: dict, *, device: str, tolerance: float) -> dict:
    """Fill only the four arms' head-delta coordinates; the worker freezes the file before observe."""
    if type(tolerance) not in (int, float) or not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError('predict requires an explicit finite nonnegative absolute tolerance')
    started = perf_counter_ns()
    root = Path(prepared_dir).resolve(strict=True)
    template = _public_template(root, manifest)
    model, layout, stored, cost = _load_parent(root, manifest, device)
    case = manifest['case']
    baseline = _baseline(model, layout, case, device)
    x_column = [x[case['edit']['input_column']] for x in baseline['v_proj_input']]
    deltas = _head_deltas(layout, case['edit'], x_column, baseline['attention_probabilities'], stored['delta_stored'])
    coordinates = {p['case_id']: p for p in template['predictions']}
    predictions = []
    for arm, values in deltas.items():
        for h, value in enumerate(values):
            row = coordinates[f'{arm}/head.{h}.delta']
            predictions.append(dict({k: row[k] for k in _COORDINATE}, theory=_THEORY, value=value,
                                    tolerance=tolerance))
    baseline.update(model_digest=manifest['model_digest'], config_digest=manifest['states']['parent']['config_digest'],
                    conditions_digest=manifest['conditions_digest'], stored_edit=stored)
    baseline['cost'].update(cost, elapsed_ns=perf_counter_ns() - started)
    return {**{k: template[k] for k in ('schema', 'source', 'model_digest', 'condition', 'conditions_digest', 'conditions')},
            'predictions': predictions, 'observations': [], 'baseline': baseline,
            'prediction_scope': 'Only the named V component at the selected o_proj input versus each arm\'s declared baseline. '
                                'The parent readings are public inputs, not forecasts. No prediction of downstream logits.'}
