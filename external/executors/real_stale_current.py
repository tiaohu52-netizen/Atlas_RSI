"""Real-trajectory stale-vs-current decision test (no stipulated rules).

The replay corpus already records real decision lineages: 'decision' materials
whose title slug repeats with successive versions (the same story question
answered differently at a later chapter), each anchored to source lines.
This measures, on real published text, whether the CURRENT version of a
recorded decision beats the STALE version an unrevised handoff would carry:

  pre-revision window  (chapters between release v1 and v2): v1 is current
  post-revision window (chapters after v2's release):        v2 is current, v1 stale

Per target chapter the same frozen Qwen2.5-0.5B + chat_slot + target_nll path
as operator/native-all scores the next real 64 tokens under slot variants
{current, stale, recent window, none}.  No rules are prescribed: the lineage,
its versions, the release times, and the reward all come from the replay.

Run from the Atlas workspace:
  ./.venv/Scripts/python.exe -B -X utf8 external/executors/real_stale_current.py \
      --out work/real-stale-current-20261123
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
DATA = ROOT / 'work/worldagent-book-replay-20261123'
sys.path.insert(0, str(DATA / 'operator'))

from memory import chat_slot, target_nll                      # noqa: E402
import run as frozen_run                                      # noqa: E402

SETTINGS = {'current_tokens': 128, 'target_prefix_tokens': 32,
            'target_tokens': 64, 'min_target_tokens': 32,
            'slot_token_cap': 384, 'post_window': 3, 'pre_window': 3}


def read_at(path, offset, size):
    with path.open('rb') as fh:
        fh.seek(offset)
        return json.loads(fh.read(size))


def load_lineages(db):
    """Group decision materials into version lineages keyed by title slug."""
    rows = db.execute(
        "select book,id,released,offset,size from materials "
        "where kind='decision' order by book,released,id").fetchall()
    groups = defaultdict(list)
    for book, mid, rel, off, size in rows:
        ev = read_at(DATA / f'native-data/{book}/stage-events.jsonl', off, size)
        slug = re.sub(r'\s*·\s*\d+\s*$', '', ev['title'])
        groups[(book, slug)].append({
            'book': book, 'material_id': mid, 'released': rel,
            'title': ev['title'], 'content': ev['content'],
            'witness': ev['provenance'][0]['witness'] if ev.get('provenance') else None,
        })
    return {k: sorted(v, key=lambda x: (x['released'], x['material_id']))
            for k, v in groups.items() if len(v) >= 2}


def chapter_tokens(db, tokenizer, book, ordinal):
    off, size = db.execute(
        'select offset,size from chapters where book=? and ordinal=?',
        (book, ordinal)).fetchone()
    ev = read_at(DATA / f'native-data/{book}/events.jsonl', off, size)
    return ev['ordinal'], tokenizer.encode(ev['text'], add_special_tokens=False)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--quick', action='store_true')
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)

    protocol = frozen_run.verify_frozen(DATA / 'operator/native-all')
    model, tokenizer, torch_version = frozen_run.load_qwen(protocol)
    print('model loaded', flush=True)

    db = sqlite3.connect(DATA / 'training.sqlite')
    lineages = load_lineages(db)
    print(f'{len(lineages)} decision lineages with >=2 versions', flush=True)
    book_max = {book: db.execute(
        'select max(ordinal) from chapters where book=?', (book,)).fetchone()[0]
        for book, _ in lineages}

    slot = chat_slot(tokenizer, [*frozen_run.VISIBLE_MESSAGES,
                                 {'role': 'user', 'content': '接上小说正文。'}])

    def prefix(material_ids, tail, known):
        carried = ()
        for ids in material_ids:
            carried += tuple(ids[:SETTINGS['slot_token_cap']])
        return slot.prefix(carried + tuple(tail)) + tuple(known)

    def encode_material(content):
        return tuple(tokenizer.encode(content, add_special_tokens=False))

    rows, skipped = [], []
    pairs_done = 0
    for (book, slug), versions in sorted(lineages.items()):
        for vi in range(1, len(versions)):
            v_old, v_new = versions[vi - 1], versions[vi]
            r1, r2 = v_old['released'], v_new['released']
            old_ids = encode_material(v_old['content'])
            new_ids = encode_material(v_new['content'])
            windows = []
            for t in range(r2 + 1, min(book_max[book], r2 + SETTINGS['post_window']) + 1):
                windows.append(('post', t, new_ids, old_ids, v_new, v_old))
            for t in range(r1 + 1, min(r2 - 1, r1 + SETTINGS['pre_window']) + 1):
                windows.append(('pre', t, old_ids, new_ids, v_old, v_new))
            for tag, t, cur_ids, stale_ids, v_cur, v_stale in windows:
                try:
                    _, prior_ids = chapter_tokens(db, tokenizer, book, t - 1)
                    _, tgt_ids = chapter_tokens(db, tokenizer, book, t)
                except TypeError:
                    skipped.append({'book': book, 'slug': slug, 'target': t,
                                    'reason': 'missing_chapter'})
                    continue
                tail = prior_ids[-SETTINGS['current_tokens']:]
                known = tgt_ids[:SETTINGS['target_prefix_tokens']]
                target = tgt_ids[SETTINGS['target_prefix_tokens']:
                                 SETTINGS['target_prefix_tokens'] + SETTINGS['target_tokens']]
                if len(target) < SETTINGS['min_target_tokens']:
                    skipped.append({'book': book, 'slug': slug, 'target': t,
                                    'reason': 'target_window_too_short'})
                    continue
                recent = prior_ids[-SETTINGS['slot_token_cap']:]
                prefixes = [
                    prefix([cur_ids], tail, known),          # current version
                    prefix([stale_ids], tail, known),        # stale/future version
                    slot.prefix(tuple(recent)) + tuple(known),   # plain recent text
                    slot.prefix(tuple(tail)) + tuple(known),     # nothing carried
                ]
                losses = target_nll(model, prefixes, tuple(target),
                                    pad_id=tokenizer.pad_token_id, device='cpu')
                rows.append({
                    'book': book, 'slug': slug, 'window': tag,
                    'target_ordinal': t,
                    'current_released': v_cur['released'],
                    'stale_released': v_stale['released'],
                    'witness_current': v_cur['witness'],
                    'witness_stale': v_stale['witness'],
                    'target_nll': dict(zip(('current', 'stale', 'recent', 'none'),
                                           losses)),
                })
            pairs_done += 1
            if args.quick and pairs_done >= 4:
                break
        if args.quick and pairs_done >= 4:
            break

    with (out / 'rows.jsonl').open('w', encoding='utf-8') as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + '\n')

    summary = {'targets': len(rows), 'skipped': len(skipped)}
    for tag in ('pre', 'post'):
        part = [r for r in rows if r['window'] == tag]
        if not part:
            continue
        s = {'n': len(part)}
        for arm in ('current', 'stale', 'recent', 'none'):
            s[arm] = mean(r['target_nll'][arm] for r in part)
        for pair_name, a, b in (('current_vs_stale', 'current', 'stale'),
                                ('current_vs_none', 'current', 'none'),
                                ('stale_vs_none', 'stale', 'none')):
            deltas = [r['target_nll'][a] - r['target_nll'][b] for r in part]
            s[pair_name] = {'mean_delta': mean(deltas),
                            'negative': sum(d < 0 for d in deltas),
                            'positive': sum(d > 0 for d in deltas),
                            'n': len(deltas)}
        summary[tag] = s
    with (out / 'measurement.json').open('w', encoding='utf-8') as fh:
        json.dump({'schema': 'real-stale-current/1', 'settings': SETTINGS,
                   'skipped_rows': skipped, 'summary': summary},
                  fh, ensure_ascii=False, indent=2, allow_nan=False)
        fh.write('\n')
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
