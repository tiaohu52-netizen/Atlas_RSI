"""Seal a shared-evidence projection before reading the withheld history-only logits."""

import argparse
from collections import Counter
from hashlib import sha256
import inspect
from pathlib import Path
from statistics import fmean

import torch
import transformers

from atlas_runtime.adapters import load as load_atlas_model
from atlas_runtime.loop_reference import reference_logits
from . import creative_counterfactual_operator as operator
from . import creative_source_interventions as source
from .creative_counterfactual_study import distribution_hash, get, publish, sha


KNOWN = ('00', '01', '11')
VERSIONS = ('keep_joint', 'odds@0.25', 'shared_mass@0.25')
PANEL = source.OLD / 'repetition_holdout.json'
FIT = source.WORK.parent / 'substitutes' / 'freeze.json'
FRESH = source.WORK / 'fresh_panel_v2.json'


def completions(tokens, suffix):
    width = len(suffix)
    found = {}
    for i in range(len(tokens)-width):
        if tokens[i:i+width] == suffix:
            found.setdefault(tokens[i+width], []).append(i)
    return found


def longest_shared_successors(prefix, history, plan):
    """Return the longest nonempty suffix with a shared contiguous next token."""
    prefix, history, plan = map(tuple, (prefix, history, plan))
    maximum = min(len(prefix), len(history)-1, len(plan)-1)
    for width in range(maximum, 0, -1):
        suffix = prefix[-width:]
        h, p = completions(history, suffix), completions(plan, suffix)
        common = sorted(h.keys() & p.keys())
        if common:
            return {'suffix_ids': list(suffix), 'support': [{'token_id': t, 'h_starts': h[t], 'p_starts': p[t]}
                                                           for t in common]}
    return None


def restore_mass(withdrawn, joint, token_ids):
    """Two-group I projection keeping the base odds in each group (log probabilities)."""
    if not token_ids:
        return withdrawn
    if withdrawn.ndim != 1 or withdrawn.shape != joint.shape:
        raise ValueError('supply aligned full-vocabulary log probability vectors')
    group = torch.zeros_like(withdrawn, dtype=torch.bool)
    group[token_ids] = True
    if group.all():
        return withdrawn
    result = withdrawn.clone()
    for mask in (group, ~group):
        desired = joint[mask].double().logsumexp(0)
        existing = withdrawn[mask].double().logsumexp(0)
        if not (torch.isfinite(existing) and torch.isfinite(desired)):
            raise ValueError('a target group needs positive mass on both finite-softmax laws')
        result[mask] = (withdrawn[mask].double() + (desired-existing)).to(result.dtype)
    return result


def provenance(args):
    selected = get(FIT)
    panel = source.load(PANEL, source.REPETITION_SHA256)['rows']
    fresh = get(FRESH)['rows']
    books = Counter(row['book'] for row in panel)
    if len(panel) != 9 or sorted(books.values()) != [3, 3, 3] or len({r['id'] for r in panel}) != 9:
        raise ValueError('expected exactly nine distinct cases from three books')
    if set(books) & (set(selected['fit_books']) | {r['book'] for r in fresh}):
        raise ValueError('the diagnostic books cannot be the development or fresh audit books')
    if selected['choice']['selected'] != VERSIONS[1]:
        raise ValueError('the prior frozen raw-odds dose must be 0.25')
    checkpoint = source.checkpoint_identity(args.model)
    if checkpoint['files_sha256'] != selected['parent_checkpoint']:
        raise ValueError('the diagnostic checkpoint differs from the previously frozen operator')
    bindings = {'panel_sha256': sha(PANEL), 'prior_dose_receipt_sha256': sha(FIT), 'fresh_panel_sha256': sha(FRESH),
                'runner_sha256': sha(Path(__file__)), 'source_prepare_sha256': sha(Path(source.__file__)),
                'odds_operator_sha256': sha(Path(operator.__file__)),
                'atlas_reference_logits_sha256': sha(Path(inspect.getsourcefile(reference_logits)))}
    return panel, {'bindings': bindings, 'checkpoint': checkpoint, 'threads': args.threads,
                   'torch': torch.__version__, 'transformers': transformers.__version__,
                   'rows': [{'id': r['id'], 'book': r['book'], 'chapter': r['chapter']} for r in panel],
                   'conditions': {'predict': list(KNOWN), 'audit': '10'}, 'versions': list(VERSIONS),
                   'rule': 'For each of the first 32 true target tokens, inspect only earlier target tokens. '
                           'Choose the longest nonempty suffix with a shared following token in separately tokenized '
                           'verified history H and raw supplied outline P. E comprises all shared successors at that length. '
                           'If E exists set Q(E)=P11(E) and keep odds of raw-odds lambda=0.25 within E and its complement. '
                           'Otherwise leave raw odds unchanged. No dose selection from these nine rows.',
                   'scope': 'Teacher-forced 32-token openings on three prior repetition-test books, outside the current development and fresh audit books. '
                            'P is the supplied SFT outline opening, not original novel prose. No generation or training.',
                   'metrics': 'Per position full-vocabulary KL(P10||estimate) and TV; report all and triggered positions, per chapter and equal-weight books.'}


def read_cell(model, row, cell):
    keep_tail = 'logits_to_keep' in inspect.signature(model.forward).parameters
    logits = reference_logits(model, 'cpu', row['conditions'][cell]['input_token_ids'],
                              row['reference_token_ids'], keep_tail)
    values = logits.float().log_softmax(-1)
    if not torch.isfinite(values).all():
        raise ValueError(f'expected finite complete vocabulary scores: {row["id"]} {cell}')
    return values


def predict_one(model, tokenizer, row):
    prepared = source.prepare(tokenizer, row, KNOWN)
    reference = prepared['reference_token_ids']
    logs = {cell: read_cell(model, prepared, cell) for cell in KNOWN}
    history, outline, _ = source.row_texts(row)
    h, p = (tokenizer.encode(text, add_special_tokens=False) for text in (history, outline))
    raw = operator.apply_effect(logs['11'], operator.plan_effect(logs['00'], logs['01'], 'odds'), .25)
    combined = raw.clone()
    triggers = []
    for i in range(len(reference)):
        if trigger := longest_shared_successors(reference[:i], h, p):
            ids = [item['token_id'] for item in trigger['support']]
            combined[i] = restore_mass(raw[i], logs['11'][i], ids)
            triggers.append({'position': i, **trigger})
    estimates = dict(zip(VERSIONS, (logs['11'], raw, combined), strict=True))
    commit = {'id': row['id'], 'book': row['book'], 'reference_ids': reference,
              'known_inputs': {cell: prepared['conditions'][cell]['input_sha256'] for cell in KNOWN},
              'shape': list(raw.shape), 'predictions_f32le_logp_sha256': {
                  label: distribution_hash(dist) for label, dist in estimates.items()},
              'source_token_ids_sha256': {label: sha256(repr(ids).encode()).hexdigest()
                                          for label, ids in (('H', h), ('P', p))},
              'triggers': triggers}
    return estimates, commit


def measure_metrics(predicted, actual):
    p = actual.exp()
    kl = ((actual-predicted)*p).sum(-1, dtype=torch.float64).clamp_min(0)
    tv = .5*(p-predicted.exp()).abs().sum(-1, dtype=torch.float64)
    return {'kl': kl.tolist(), 'tv': tv.tolist()}


def score_one(estimate, actual, committed, tokenizer):
    positions = {r['position']: r for r in committed['triggers']}
    metrics = {name: measure_metrics(value, actual) for name, value in estimate.items()}
    records = []
    for i, item in positions.items():
        ids = [entry['token_id'] for entry in item['support']]
        decoded = tokenizer.decode(item['suffix_ids'], clean_up_tokenization_spaces=False)
        group_mass = {name: vector[i, ids].double().logsumexp(0).exp().item()
                      for name, vector in {'actual': actual, **estimate}.items()}
        if abs(group_mass[VERSIONS[0]]-group_mass[VERSIONS[2]]) > 2e-6:
            raise ValueError('the dense projection missed its frozen aggregate mass constraint')
        records.append({**item, 'suffix_text': decoded, 'successors': tokenizer.convert_ids_to_tokens(ids),
                        'author_token_id': committed['reference_ids'][i],
                        'group_mass': group_mass,
                        'local_scores': {name: {k: xs[i] for k, xs in values.items()}
                                         for name, values in metrics.items()},
                        'id': committed['id'], 'book': committed['book']})
    return {'id': committed['id'], 'book': committed['book'], 'trigger_count': len(positions),
            'positions': metrics, 'triggers': records,
            'actual_10_f32le_logp_sha256': distribution_hash(actual)}


def aggregate(rows):
    groups = {'all': rows, **{b: [r for r in rows if r['book'] == b] for b in sorted({r['book'] for r in rows})}}
    result = {}
    for book, cases in groups.items():
        triggered = sum(r['trigger_count'] for r in cases)
        all_metrics = {name: {metric: fmean(x for r in cases for x in r['positions'][name][metric])
                              for metric in ('kl', 'tv')} for name in VERSIONS}
        trigger_metrics = {name: {metric: fmean(t['local_scores'][name][metric] for r in cases for t in r['triggers'])
                                  for metric in ('kl', 'tv')} for name in VERSIONS} if triggered else None
        result[book] = {'all': all_metrics, 'triggered_only': trigger_metrics,
                        'triggered_positions': triggered,
                        'position_count': len(cases)*source.TARGET_TOKENS}
    return result


def verify_file(path, expected):
    if not expected or sha(path) != expected:
        raise ValueError(f'a matching separately supplied frozen hash is required: {path}')
    return get(path)


@torch.inference_mode()
def run(args):
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    panel, identity = provenance(args)
    frozen_file = args.out / 'protocol.json'
    pred_file = args.out / 'predictions.json'
    if args.phase == 'freeze':
        publish(frozen_file, identity)
        print('protocol', sha(frozen_file), flush=True)
        return
    if verify_file(frozen_file, args.protocol_sha256) != identity:
        raise ValueError('frozen protocol or parent identity changed')
    if args.phase == 'audit':
        commit = verify_file(pred_file, args.predictions_sha256)
        if (commit['protocol_sha256'] != args.protocol_sha256 or commit['seen'] != list(KNOWN)
                or [x['id'] for x in commit['rows']] != [r['id'] for r in panel]):
            raise ValueError('prediction receipt does not exclusively cover the three pre-reveal cells')
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    loaded = load_atlas_model(str(args.model.resolve()), device='cpu', dtype=torch.bfloat16,
                              local_files_only=True, trust_remote_code=False)
    rows = []
    try:
        model = loaded.model.eval().requires_grad_(False)
        for index, row in enumerate(panel):
            estimates, record = predict_one(model, tokenizer, row)
            if args.phase == 'predict':
                rows.append(record)
            else:
                if record != commit['rows'][index]:
                    raise ValueError(f'full-vocabulary or trigger replay failed before observing 10: {row["id"]}')
                held_out = source.prepare(tokenizer, row, ('10',))
                if held_out['reference_token_ids'] != record['reference_ids']:
                    raise ValueError('the held-out target changed')
                actual = read_cell(model, held_out, '10')
                case = score_one(estimates, actual, record, tokenizer)
                case['input_10_sha256'] = held_out['conditions']['10']['input_sha256']
                rows.append(case)
            print(args.phase, row['id'], len(record['triggers']), flush=True)
    finally:
        loaded.close()
    if args.phase == 'predict':
        publish(pred_file, {'protocol_sha256': args.protocol_sha256, 'seen': list(KNOWN),
                            'forward_calls': len(rows)*len(KNOWN), 'rows': rows})
        print('predictions', sha(pred_file), flush=True)
    else:
        triggers = [t for row in rows for t in row['triggers']]
        delta_kl = lambda t: t['local_scores'][VERSIONS[2]]['kl']-t['local_scores'][VERSIONS[1]]['kl']
        examples = {'smallest_kl_delta': min(triggers, key=delta_kl),
                    'largest_kl_delta': max(triggers, key=delta_kl)} if triggers else None
        summary = aggregate(rows)
        publish(args.out / 'audit.json', {'protocol_sha256': args.protocol_sha256,
                'predictions_sha256': args.predictions_sha256, 'known_calls_replayed': 3*len(rows),
                'held_out_forward_calls': len(rows), 'rows': rows, 'summary': summary, 'examples': examples})
        print(summary['all'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('freeze', 'predict', 'audit'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--model', type=Path, default=source.MODEL)
    parser.add_argument('--threads', type=int, choices=(1, 2), default=1)
    parser.add_argument('--protocol-sha256')
    parser.add_argument('--predictions-sha256')
    run(parser.parse_args())
