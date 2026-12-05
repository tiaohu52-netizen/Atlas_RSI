"""Specimen v2: multi-material carry state under the REAL write pattern.

The real replay stream contains ONLY create operations: 2,661/2,661 proposals
are operation='create', status='pending'; zero updates, zero supersedes.
Creates arrive in bursts (81% of inter-create gaps are 0 chapters), spread
across the book. There is no observed lineage/revision semantics, so this
world has none: materials are independent entities, each created once at a
burst point; later chapters may be *consequence* chapters whose decisive
token depends on that material's value. The truth question is pure RETENTION:
can the operator keep entity i's block until its consequences pass, while
many entities stay live under a bounded carry budget?

Ground truth is parameterized and known: which material each consequence
chapter needs, which carry-set contents suffice. Same machinery as the real
study: dense_toy decoder trained on fresh books, budgeted_slate /
candidate_features / online_update / target_nll for the operator arms.

Run from the Atlas workspace:
  ./.venv/Scripts/python.exe -B -X utf8 external/executors/specimen_materials.py \
      --out work/specimen-materials-20261123 --quick
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import random
import sys
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'work/worldagent-book-replay-20261123/operator'))

from atlas_runtime.synth import dense_toy                      # noqa: E402
from memory import HistoricalBlock, budgeted_slate, candidate_features, \
    target_nll                                                 # noqa: E402
import online                                                  # noqa: E402


# ------------------------------------------------------------------ vocabulary

PAD = 0
OPEN = (1, 2, 3, 4)
FILL = tuple(range(5, 17))            # 12 shared filler tokens
SIG = tuple(range(17, 33))            # 16 per-chapter signature tokens
ID = tuple(range(33, 41))             # 8 material-identity tokens
VAL = {0: 41, 1: 42}                  # value marker tokens inside a create block
WA = tuple(range(43, 51))             # payoff vocabulary under value A
WB = tuple(range(51, 59))             # payoff vocabulary under value B
VOCAB = 59
MARKER_SET = set(ID) | set(VAL.values())
W_OF_V = {0: WA, 1: WB}

CH_LEN = 16        # tokens per chapter == one history window
KNOWN = 4          # visible leading tokens of the target chapter
BUDGET = 4         # carry-set capacity in blocks (swept)


# ------------------------------------------------------------------ generator

def make_book(rng, *, chapters=160, n_bursts=4, mats_per_burst=2,
              payoffs_per_mat=(2, 4)):
    """Pure-create world. Returns (chapters, materials, payoffs).

    materials: [{'id': i, 'create': c, 'value': v}]
    payoffs:   [{'chapter': t, 'material': i}]
    Burst placement follows the real pattern: create positions spread over
    the book, bursts separated by long quiet stretches, creates inside a
    burst at consecutive chapters.
    """
    materials = []
    bursts = sorted(rng.sample(range(8, chapters - 8), n_bursts))
    # enforce real-scale quiet stretches between bursts
    for k in range(1, n_bursts):
        if bursts[k] - bursts[k - 1] < 15:
            bursts[k] = min(chapters - 8, bursts[k - 1] + 15 + rng.randrange(0, 15))
    taken = set()
    mid = 0
    for b in bursts:
        for j in range(mats_per_burst):
            c = b + j
            if c in taken or mid >= len(ID):
                continue
            taken.add(c)
            materials.append({'id': mid, 'create': c, 'value': rng.randrange(2)})
            mid += 1
    payoffs = []
    for m in materials:
        n_p = rng.randrange(*payoffs_per_mat)
        span = list(range(m['create'] + 4, chapters - 1))
        rng.shuffle(span)
        got = 0
        for t in span:
            if got >= n_p or t in taken:
                continue
            taken.add(t)
            payoffs.append({'chapter': t, 'material': m['id']})
            got += 1
    create_at = {m['create']: m for m in materials}
    payoff_at = {p['chapter']: p for p in payoffs}
    sigs = [(rng.choice(SIG), rng.choice(SIG)) for _ in range(chapters)]
    chapters_tokens = []
    for i in range(chapters):
        own_sig = sigs[i]
        prev_sig = sigs[i - 1] if i else own_sig
        if i in payoff_at:
            m = materials[payoff_at[i]['material']]
            # body[0] names the material; body[1] is the decisive token that
            # needs the carried create-block (id+value) to be predictable.
            body = [ID[m['id']], rng.choice(W_OF_V[m['value']])] + \
                   [rng.choice(FILL) for _ in range(CH_LEN - KNOWN - 2)]
        elif i in create_at:
            m = create_at[i]
            body = ([rng.choice(prev_sig) for _ in range(4)]
                    + [ID[m['id']]] * 3 + [VAL[m['value']]] * 3
                    + list(own_sig))
        else:
            body = ([rng.choice(prev_sig) for _ in range(4)]
                    + list(own_sig)
                    + [rng.choice(FILL) for _ in range(6)])
        chapters_tokens.append(tuple(OPEN) + tuple(body))
    return chapters_tokens, materials, payoffs


def marker_density(block):
    return sum(t in MARKER_SET for t in block.tokens) / len(block.tokens)


def block_of(ordinal, tokens):
    return HistoricalBlock(f'ch{ordinal}', ordinal, 0, tuple(tokens))


def history_blocks(chapters, target_ordinal):
    for i in range(target_ordinal - 1):
        yield block_of(i, chapters[i])


# ------------------------------------------------------------------ decoder

def pad_slot(blocks, budget=BUDGET):
    ids = []
    for b in blocks[:budget]:
        ids.extend(b.tokens)
    ids.extend([PAD] * (budget * CH_LEN - len(ids)))
    return ids


def train_decoder(book_stream, *, steps=2000, batch=32, lr=1e-3,
                  payoff_rate=.65, hidden=128, layers=3, seed=11, log=print):
    model = dense_toy(vocab_size=VOCAB, hidden_size=hidden,
                      num_hidden_layers=layers, num_attention_heads=4,
                      num_key_value_heads=4, seed=seed)
    rng = random.Random(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for step in range(steps):
        seqs, labels = [], []
        for _ in range(batch):
            chapters, materials, payoffs = book_stream(rng)
            creates = {m['create']: m['id'] for m in materials}
            if payoffs and rng.random() < payoff_rate:
                p = rng.choice(payoffs)
                t = p['chapter']
            else:
                t = rng.choice([i for i in range(2, len(chapters))
                                if i not in creates])
                p = next((x for x in payoffs if x['chapter'] == t), None)
            pool = [b for b in history_blocks(chapters, t)
                    if marker_density(b) == 0]
            slot_blocks = []
            if p is not None and rng.random() < .5:
                need = materials[p['material']]['create']
                slot_blocks.append(block_of(need, chapters[need]))
            while len(slot_blocks) < BUDGET and pool and rng.random() < .9:
                slot_blocks.append(rng.choice(pool))
            seq = pad_slot(slot_blocks) + list(chapters[t - 1]) + list(chapters[t])
            seqs.append(seq[:-1])
            lab = list(seq[1:])
            cut = (BUDGET + 1) * CH_LEN + KNOWN - 1
            lab[:cut] = [-100] * cut
            labels.append(lab)
        x = torch.tensor(seqs)
        y = torch.tensor(labels)
        loss = F.cross_entropy(model(input_ids=x).logits.view(-1, VOCAB).float(),
                               y.view(-1), ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 200 == 0 or step == steps - 1:
            log(f'decoder step {step} loss {float(loss.detach()):.4f}')
    return model.eval().requires_grad_(False)


@torch.no_grad()
def material_probe(model, books, *, n=12):
    """Decisive-token (body[1]) NLL: slot with needed create-block vs without."""
    sums = {'with_need': 0.0, 'without': 0.0}
    tot = 0
    for chapters, materials, payoffs in books[:n]:
        for p in payoffs:
            t = p['chapter']
            need = materials[p['material']]['create']
            pool = [b for b in history_blocks(chapters, t)
                    if marker_density(b) == 0][:BUDGET - 1]
            pos = (BUDGET + 1) * CH_LEN + KNOWN + 1  # seq index of body[1]
            for name, extra in (('with_need', [block_of(need, chapters[need])]),
                                ('without', [])):
                seq = pad_slot(extra + pool) + list(chapters[t - 1]) + list(chapters[t])
                logits = model(input_ids=torch.tensor([seq[:-1]])).logits[0]
                lp = F.log_softmax(logits[pos - 1].float(), -1)
                sums[name] -= float(lp[seq[pos]])
            tot += 1
    return {k: round(v / max(1, tot), 3) for k, v in sums.items()}


class ToyScorer:
    def __init__(self, model):
        self._model = model
        self.config = model.config

    def base_model(self, input_ids=None, attention_mask=None, use_cache=False):
        return SimpleNamespace(last_hidden_state=self._model.encode(input_ids))

    def get_output_embeddings(self):
        return self._model.get_output_embeddings()


def slot_nll(scorer, blocks, tail, known, target):
    prefix = tuple(pad_slot(blocks)) + tuple(tail) + tuple(known)
    return target_nll(scorer, [prefix], tuple(target), pad_id=PAD, device='cpu')[0]


def solo_nll(scorer, block, tail, known, target):
    return slot_nll(scorer, [block] if block else [], tail, known, target)


# ------------------------------------------------------------------ operator arms

class OnlineSelector:
    """Scores each block by its solo-slot loss; the slot = top-B scores."""

    def __init__(self, dims, *, lr=.075, temperature=1.0, l2=.001):
        self.w = torch.zeros(dims, requires_grad=True)
        self.opt = torch.optim.AdamW([self.w], lr=lr, weight_decay=0.0)
        self.temperature, self.l2 = temperature, l2

    def top(self, feats, k):
        return [int(i) for i in (feats @ self.w.detach()).argsort(
            descending=True)[:k]]

    def update(self, feats, losses):
        online.online_update(self.w, self.opt, feats, losses,
                             temperature=self.temperature, l2=self.l2)


def _slate_for(history, target_ordinal, query, width, step_seed):
    return budgeted_slate(iter(history), cutoff=target_ordinal, query=query,
                          budget=CH_LEN, width=width, seed=step_seed)


def replay_books(books, scorer, *, seed=600220, width=4, budget=BUDGET):
    """Carry-set replay: each arm composes a <=budget slot per step.

    Arms:
      recent   -- the last `budget` chapter windows
      online4  -- real 4-feature selector, online-updated, top-budget scores
      online5  -- + marker (create-block) density channel
      pin      -- carries every observed create-block, most recent `budget`
      oracle   -- if the needed block is in the union, it is carried
    """
    rows = []
    for book_id, (chapters, materials, payoffs) in enumerate(books):
        need_at = {p['chapter']: materials[p['material']]['create']
                   for p in payoffs}
        create_ord = {m['create'] for m in materials}
        pin_set = []           # ordinals of observed create-blocks, newest last
        incumbents = {'online4': [], 'online5': []}
        sels = {'online4': OnlineSelector(4),
                'online5': OnlineSelector(5)}
        for t in range(3, len(chapters)):
            history = list(history_blocks(chapters, t))
            if len(history) < 2:
                continue
            tail = chapters[t - 1]
            known, target = chapters[t][:KNOWN], chapters[t][KNOWN:]
            query = tuple(tail) + tuple(known)
            step_seed = int.from_bytes(sha256(json.dumps(
                [seed, book_id, t]).encode()).digest()[:8], 'big')
            slate = _slate_for(history, t, query, width, step_seed)
            inc_blocks = {n: [b for b in incumbents[n]] for n in sels}
            union = online.merge_union(
                slate, [b for n in sels for b in inc_blocks[n]]
                + [block_of(o, chapters[o]) for o in pin_set[-budget:]])
            solo = [solo_nll(scorer, b, tail, known, target) for b in union]
            # pin observes create-blocks once they are history
            for o in sorted(create_ord):
                if o <= t - 2 and o not in pin_set:
                    pin_set.append(o)
            need = need_at.get(t)
            truth = {
                'book_id': book_id, 'target_ordinal': t,
                'is_payoff': need is not None, 'need': need,
                'need_in_union': [i for i, b in enumerate(union)
                                  if b.ordinal == need] if need is not None
                else [],
                'n_creates_seen': len(pin_set),
                'union_ordinals': [b.ordinal for b in union],
            }
            rec = {'truth': truth, 'arms': {}}

            def choose(blocks_idx):
                blocks = [union[i] for i in blocks_idx[:budget]]
                return {'idx': blocks_idx,
                        'loss': slot_nll(scorer, blocks, tail, known, target),
                        'hit': (need is not None
                                and any(b.ordinal == need for b in blocks))}

            rec['arms']['recent'] = choose(
                sorted(range(len(union)),
                       key=lambda i: union[i].ordinal, reverse=True))
            rec['arms']['oracle'] = choose(
                (truth['need_in_union'] or
                 sorted(range(len(union)),
                        key=lambda i: union[i].ordinal, reverse=True))
                + sorted(range(len(union)),
                         key=lambda i: union[i].ordinal, reverse=True))
            rec['arms']['pin'] = choose(
                [next(i for i, b in enumerate(union) if b.ordinal == o)
                 for o in pin_set[-budget:]
                 if any(b.ordinal == o for b in union)]
                or [0])
            for name, sel in sels.items():
                ch = ['marker'] if name == 'online5' else []
                base = candidate_features(union, cutoff=t, query=query)
                if ch:
                    mk = torch.tensor([[marker_density(b)] for b in union],
                                      dtype=torch.float32)
                    feats = torch.cat([base, mk], dim=1)
                else:
                    feats = base
                top = sel.top(feats, budget)
                rec['arms'][name] = choose(top)
                rec['arms'][name]['weights'] = sel.w.detach().tolist()
                sel.update(feats, solo)
                incumbents[name] = [union[i] for i in top]
            rows.append(rec)
    return rows


def summarize(rows):
    payoff = [r for r in rows if r['truth']['is_payoff']]
    out = {'steps': len(rows), 'payoff_steps': len(payoff)}
    out['need_union_coverage'] = mean(
        bool(r['truth']['need_in_union']) for r in payoff) if payoff else None
    for arm in rows[0]['arms'] if rows else []:
        out[arm] = {
            'payoff_hit': mean(a['hit'] for r in payoff
                               for a in [r['arms'][arm]]),
            'payoff_nll': mean(r['arms'][arm]['loss'] for r in payoff),
            'all_nll': mean(r['arms'][arm]['loss'] for r in rows),
        }
    # hit rate vs number of creates already seen (retention under pressure)
    buckets = {}
    for r in payoff:
        buckets.setdefault(min(r['truth']['n_creates_seen'], 8), []).append(r)
    out['hit_by_seen'] = {
        k: {arm: mean(r['arms'][arm]['hit'] for r in v)
            for arm in rows[0]['arms']}
        for k, v in sorted(buckets.items())}
    return out


# ------------------------------------------------------------------ main

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--quick', action='store_true')
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)

    rng = random.Random(600223)
    n_eval = 8 if args.quick else 40
    print('training decoder (pure-create world)', flush=True)
    model = train_decoder(lambda r: make_book(r),
                          steps=400 if args.quick else 3000)
    scorer = ToyScorer(model)
    probe_books = [make_book(random.Random(600312 + i)) for i in range(12)]
    control = material_probe(model, probe_books)
    print('control (with_need vs without):', control, flush=True)

    worlds = {'m4': dict(n_bursts=2)} if args.quick else {
        'm4': dict(n_bursts=2), 'm6': dict(n_bursts=3),
        'm8': dict(n_bursts=4)}
    table = {}
    for wname, wkw in worlds.items():
        books = [make_book(rng, **wkw) for _ in range(n_eval)]
        for budget in ((2,) if args.quick else (2, 4)):
            rows = replay_books(books, scorer, budget=budget)
            key = f'{wname}/B{budget}'
            table[key] = summarize(rows)
            print(f'{key}:',
                  {a: round(v['payoff_hit'], 3)
                   for a, v in table[key].items()
                   if isinstance(v, dict) and 'payoff_hit' in v}, flush=True)
            if wname == 'm8' and budget == 4:
                with (out / 'steps.jsonl').open('w', encoding='utf-8') as fh:
                    for r in rows:
                        fh.write(json.dumps(r, ensure_ascii=False, default=str)
                                 + '\n')
    study = {
        'schema': 'specimen-materials/1',
        'real_write_pattern': ('all creates (2661/2661 proposals), bursts at '
                               'same-chapter gaps, ~15/book, all pending; '
                               'zero update/supersede observed in replay'),
        'control': control,
        'table': table,
        'note': ('Physical slot is always BUDGET=4 wide (trained layout); the '
                 'budget parameter is how many carried blocks an arm may hold. '
                 'm4/m8/m12 = expected materials per book (burst count x2).'),
    }
    with (out / 'measurement.json').open('w', encoding='utf-8') as fh:
        json.dump(study, fh, ensure_ascii=False, indent=2, allow_nan=False)
        fh.write('\n')


if __name__ == '__main__':
    main()
