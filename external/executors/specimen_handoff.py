"""Specimen: cross-call handoff with planted ground truth.

A parametric serial-fiction process: at a *commit* chapter the author fixes a
decision D in {A,B} (the chapter carries D marker tokens); a later *payoff*
chapter's content is drawn from vocabulary W_D, so the correct text is only
predictable if D survives the handoff. Half of the books carry a *revision*
chapter that flips D to D', after which payoffs need the newer decision.
The truth is known at every step: which blocks are load-bearing and which
payoff needs which D.

A dense_toy decoder is trained on freshly generated books so the dependence
is a real learned mechanism, not an oracle table (control: payload-token NLL
under slot=latest-decision vs empty vs stale marker). Then the SAME operator
code as the real-book study (candidate_features / budgeted_slate /
online_update / target_nll) replays the books with a one-block memory slot.
Arms compare recent, online-updated selectors on the real four features plus
marker/incumbent channels, a hand-coded "hold the newest observed decision"
persistence rule, and the union-constrained oracle -- separating "signal too
weak" from "re-selection cannot sustain carried state".

Run from the Atlas workspace:
  ./.venv/Scripts/python.exe -B -X utf8 external/executors/specimen_handoff.py \
      --out work/specimen-handoff-20261123 --quick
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
    fit_selector, target_nll                                   # noqa: E402
import online                                                  # noqa: E402


# ------------------------------------------------------------------ vocabulary

PAD = 0
OPEN = (1, 2, 3, 4)
FILL = tuple(range(5, 17))            # 12 shared filler tokens
SIG = tuple(range(17, 33))            # 16 per-chapter signature tokens
WA = tuple(range(33, 41))             # payoff vocabulary under decision A
WB = tuple(range(41, 49))             # payoff vocabulary under decision B
DA, DB = 49, 50                       # decision markers
VOCAB = 51

CH_LEN = 16        # tokens per chapter == one history window
KNOWN = 4          # visible leading tokens of the target chapter
TAIL = 16          # visible tail of the previous chapter
MARKER_SET = {DA, DB}
W_OF_D = {0: WA, 1: WB}
D_TOKEN = {0: DA, 1: DB}


# ------------------------------------------------------------------ generator

def make_book(rng, *, chapters=60, n_events=3, revision=False):
    """Return (chapters, events) for one synthetic serialized book.

    Commits are spread across the book (~every `chapters/(n_events+1)`), so a
    revision can always be placed strictly between the first payoff and the
    last commit: every revision book exercises BOTH regimes at payoff time.
    """
    events = []
    taken = set()
    spacing = (chapters - 12) // (n_events + 1)
    for k in range(n_events):
        commit = 6 + k * spacing + rng.randrange(0, spacing // 3 + 1)
        gap = rng.choice((8, 12, 16))
        payoff = commit + gap
        while commit in taken or payoff in taken or payoff >= chapters - 1:
            commit += 1
            payoff += 1
        taken.update((commit, payoff))
        events.append({'commit': commit, 'payoff': payoff, 'gap': gap})
    d0 = rng.randrange(2)
    events.sort(key=lambda e: e['commit'])
    # Decision timeline: each commit sets the current regime; a revision flips it.
    decision_points = [(ev['commit'], d0) for ev in events]
    if revision:
        lo = events[0]['payoff'] + 1
        hi = events[-1]['commit']
        rev_choices = [p for p in range(lo, hi) if p not in taken]
        if rev_choices:
            rev = rng.choice(rev_choices)
            taken.add(rev)
            decision_points.append((rev, 1 - d0))
            decision_points.sort()
    # materialize per-position regime (each payoff uses the latest decision before it)
    pos_sorted = sorted(decision_points)
    regime = []
    idx = 0
    cur = pos_sorted[0][1]
    for i in range(chapters):
        while idx < len(pos_sorted) and pos_sorted[idx][0] <= i:
            cur = pos_sorted[idx][1]
            idx += 1
        regime.append(cur)
    for ev in events:
        ev['d'] = regime[ev['payoff']] if ev['payoff'] is not None else None
        ev['commit_d'] = regime[ev['commit']]
    if revision:
        for pos, dv in decision_points:
            if dv != d0:
                events.append({'commit': pos, 'payoff': None, 'revision': True,
                               'd': dv, 'commit_d': dv})
    sigs = [(rng.choice(SIG), rng.choice(SIG)) for _ in range(chapters)]
    kind, d_at = {}, {}
    for ev in events:
        kind[ev['commit']] = 'revision' if ev.get('revision') else 'commit'
        d_at[ev['commit']] = regime[ev['commit']]
        if ev['payoff'] is not None:
            kind[ev['payoff']] = 'payoff'
            d_at[ev['payoff']] = ev['d']
    chapters_tokens = []
    for i in range(chapters):
        role = kind.get(i, 'ordinary')
        own_sig = sigs[i]
        prev_sig = sigs[i - 1] if i else own_sig
        if role == 'payoff':
            # One decisive payload token then filler: no earlier target token can
            # reveal D, so the slot's marker is the ONLY way to predict it.
            body = [rng.choice(W_OF_D[d_at[i]])] + \
                   [rng.choice(FILL) for _ in range(CH_LEN - KNOWN - 1)]
        elif role in ('commit', 'revision'):
            body = ([rng.choice(prev_sig) for _ in range(4)]
                    + [D_TOKEN[d_at[i]]] * 6 + list(own_sig))
        else:
            body = ([rng.choice(prev_sig) for _ in range(4)]
                    + list(own_sig)
                    + [rng.choice(FILL) for _ in range(6)])
        chapters_tokens.append(tuple(OPEN) + tuple(body))
    return chapters_tokens, events


def marker_density(block):
    return sum(t in MARKER_SET for t in block.tokens) / len(block.tokens)


def decision_points(events):
    """Sorted (position, marker_value) for every commit/revision block."""
    return sorted((e['commit'], e['commit_d']) for e in events)


def latest_decision(points, bound_ordinal):
    """The decision point that sets the regime for a target at bound_ordinal+1."""
    eligible = [pos for pos, _ in points if pos <= bound_ordinal]
    return max(eligible) if eligible else None


def block_of(ordinal, tokens):
    return HistoricalBlock(f'ch{ordinal}', ordinal, 0, tuple(tokens))


def history_blocks(chapters, target_ordinal):
    """Full chapters before the target, minus the visible previous-chapter tail
    (tail covers the whole chapter here, so history ends at target_ordinal-2)."""
    for i in range(target_ordinal - 1):
        yield block_of(i, chapters[i])


# ------------------------------------------------------------------ decoder

def train_decoder(book_stream, *, steps=2000, batch=32, lr=3e-3, payoff_rate=.5,
                  hidden=128, layers=3, seed=11, log=print, probe=None,
                  probe_every=0):
    """Fit the toy decoder on freshly generated books (no repeats).

    A finite book set lets the model memorize chapter signatures instead of
    learning the marker->payoff mechanism; streaming new books forces the
    general mechanism because memorization cannot help.
    """
    model = dense_toy(vocab_size=VOCAB, hidden_size=hidden, num_hidden_layers=layers,
                      num_attention_heads=4, num_key_value_heads=4, seed=seed)
    rng = random.Random(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for step in range(steps):
        seqs, labels = [], []
        for _ in range(batch):
            chapters, events = book_stream(rng)
            chapter_count = len(chapters)
            payoffs = [ev['payoff'] for ev in events if ev['payoff']]
            decisions = {e['commit'] for e in events}
            if payoffs and rng.random() < payoff_rate:
                t = rng.choice(payoffs)
            else:
                t = rng.choice([i for i in range(2, chapter_count)
                                if i not in decisions])
            pool = [b for b in history_blocks(chapters, t)
                    if marker_density(b) == 0]
            correct_pos = latest_decision(decision_points(events), t - 2)
            correct = next((b for b in history_blocks(chapters, t)
                            if b.ordinal == correct_pos), None)
            r = rng.random()
            if correct is not None and r < .5:
                slot = correct
            elif r < .9 and pool:
                slot = rng.choice(pool)
            else:
                slot = None
            slot_ids = list(slot.tokens) if slot else [PAD] * CH_LEN
            seq = slot_ids + list(chapters[t - 1]) + list(chapters[t])
            seqs.append(seq[:-1])
            lab = list(seq[1:])
            lab[:2 * CH_LEN + KNOWN - 1] = [-100] * (2 * CH_LEN + KNOWN - 1)
            labels.append(lab)
        x = torch.tensor(seqs)
        y = torch.tensor(labels)
        loss = F.cross_entropy(model(input_ids=x).logits.view(-1, VOCAB).float(),
                               y.view(-1), ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 100 == 0 or step == steps - 1:
            log(f'decoder step {step} loss {float(loss.detach()):.4f}')
        if probe is not None and probe_every and (step + 1) % probe_every == 0:
            log(f'  probe@{step + 1}: {probe(model)}')
    return model.eval().requires_grad_(False)


@torch.no_grad()
def marker_probe(model, books, *, n=12):
    """Payload-token NLL by slot: correct latest decision vs empty vs stale.

    Greedy argmax cannot see this pathway (a single sig token outranks any one
    W token under the mixture), so the probe scores the gold payload directly.
    """
    sums = {'correct': 0.0, 'none': 0.0, 'stale': 0.0}
    tot = 0
    for chapters, events in books[:n]:
        points = decision_points(events)
        for ev in events:
            if ev['payoff'] is None:
                continue
            t = ev['payoff']
            correct_pos = latest_decision(points, t - 2)
            if correct_pos is None:
                continue
            stales = [p for p, _ in points if p != correct_pos]
            slots = {'correct': block_of(correct_pos, chapters[correct_pos]),
                     'none': None,
                     'stale': block_of(stales[-1], chapters[stales[-1]])
                     if stales else None}
            for name, slot in slots.items():
                if slot is None and name == 'stale':
                    continue
                slot_ids = list(slot.tokens) if slot else [PAD] * CH_LEN
                seq = slot_ids + list(chapters[t - 1]) + list(chapters[t])
                logits = model(input_ids=torch.tensor([seq[:-1]])).logits[0]
                lp = F.log_softmax(logits[2 * CH_LEN + KNOWN - 1].float(), -1)
                sums[name] -= float(lp[chapters[t][KNOWN]])
            tot += 1
    return {k: round(v / max(1, tot), 3) for k, v in sums.items()}


class ToyScorer:
    """Adapt dense_toy to the base_model/get_output_embeddings surface of target_nll."""

    def __init__(self, model):
        self._model = model
        self.config = model.config

    def base_model(self, input_ids=None, attention_mask=None, use_cache=False):
        # target_nll right-pads; causal attention never reaches padding, so the
        # absent mask changes nothing here.
        return SimpleNamespace(last_hidden_state=self._model.encode(input_ids))

    def get_output_embeddings(self):
        return self._model.get_output_embeddings()


def nll(scorer, slot, tail, known, target):
    """Mean NLL of target tokens under slot+tail+known via the real target_nll path.

    Same layout as decoder training: the slot is always CH_LEN tokens (PADs
    when empty) and the target chapter's visible KNOWN tokens precede it.
    """
    slot_ids = list(slot.tokens) if slot else [PAD] * CH_LEN
    prefix = tuple(slot_ids) + tuple(tail) + tuple(known)
    return target_nll(scorer, [prefix], tuple(target), pad_id=PAD, device='cpu')[0]


# ------------------------------------------------------------------ operator arms

class OnlineSelector:
    def __init__(self, dims, *, lr=.075, temperature=1.0, l2=.001):
        self.w = torch.zeros(dims, requires_grad=True)
        self.opt = torch.optim.AdamW([self.w], lr=lr, weight_decay=0.0)
        self.temperature, self.l2 = temperature, l2

    def pick(self, feats):
        return int((feats @ self.w.detach()).argmax())

    def update(self, feats, losses):
        online.online_update(self.w, self.opt, feats, losses,
                             temperature=self.temperature, l2=self.l2)


def channel_matrix(union, cutoff, query, incumbent, channels):
    """Feature matrix for the union under one arm's channel configuration.

    channels: subset of 'marker' (decision-marker density), 'incumbent' (this
    arm holds the block), 'marker_x_inc' (conjunction: held AND a decision
    block -- lets a linear rule express 'keep a carried decision').
    """
    base = candidate_features(union, cutoff=cutoff, query=query)
    inc_ordinal = incumbent.ordinal if incumbent is not None else -1
    marker = torch.tensor([[marker_density(b)] for b in union], dtype=torch.float32)
    inc = torch.tensor([[float(b.ordinal == inc_ordinal)] for b in union],
                       dtype=torch.float32)
    cols = [base]
    if 'marker' in channels:
        cols.append(marker)
    if 'incumbent' in channels:
        cols.append(inc)
    if 'marker_x_inc' in channels:
        cols.append(marker * inc)
    if 'marker_x_rec' in channels:
        cols.append(marker * base[:, 3:4])
    return torch.cat(cols, dim=1)


class FrozenSelector:
    """Preset weights, same pick/incumbent interface, no updates."""

    def __init__(self, w):
        self.w = torch.as_tensor(w, dtype=torch.float32)

    def update(self, feats, losses):
        return None


def _slate_for(history, target_ordinal, query, width, step_seed):
    return budgeted_slate(iter(history), cutoff=target_ordinal, query=query,
                          budget=CH_LEN, width=width, seed=step_seed)


def collect_slates(books, scorer, *, seed=600220, width=4):
    """Walk books under the pin rule; record measured slates for offline fitting.

    The incumbent in each record is the block the pin rule held, so channels
    like 'incumbent'/'marker_x_inc' see nonzero values during fitting.
    """
    recs = []
    for book_id, (chapters, events) in enumerate(books):
        pin_inc = None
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
            union = online.merge_union(slate, [pin_inc])
            losses = [nll(scorer, b, tail, known, target) for b in union]
            recs.append({'union': union, 'losses': losses, 'cutoff': t,
                         'query': query, 'incumbent': pin_inc})
            mids = [i for i, b in enumerate(union) if marker_density(b)]
            if mids:
                choice = max(mids, key=lambda i: union[i].ordinal)
            elif (pin_inc is not None
                  and any(b.ordinal == pin_inc.ordinal for b in union)):
                choice = next(i for i, b in enumerate(union)
                              if b.ordinal == pin_inc.ordinal)
            else:
                choice = 0
            pin_inc = union[choice]
    return recs


def fit_offline(recs, channels, *, steps=400, lr=.05, temperature=1.0):
    """Batch-fit selector weights on measured slates (real fit_selector path)."""
    slates = [(channel_matrix(r['union'], r['cutoff'], r['query'],
                              r['incumbent'], channels), r['losses'])
              for r in recs]
    return fit_selector(slates, steps=steps, lr=lr, temperature=temperature)


def replay_books(books, scorer, *, seed=600220, width=4, update_loss='target',
                 online_channels=None, presets=None):
    """One pass over books; returns per-step rows for every arm.

    update_loss: 'target' (12-token mean, real protocol) or 'payload'
    (single decisive token) for the selectors' gradient signal; arm losses
    are always recorded on the full target.
    presets: {name: (channels, weights)} frozen offline-fitted arms.
    """
    if online_channels is None:
        online_channels = {'o4': [], 'o5': ['marker'],
                           'o7': ['marker', 'incumbent', 'marker_x_inc'],
                           'o9': ['marker', 'marker_x_rec']}
    arms = {name: {'channels': ch,
                   'sel': OnlineSelector(4 + len(ch)), 'frozen': False}
            for name, ch in online_channels.items()}
    for name, (ch, w) in (presets or {}).items():
        arms[name] = {'channels': list(ch), 'sel': FrozenSelector(w),
                      'frozen': True}
    rows = []
    for book_id, (chapters, events) in enumerate(books):
        points = decision_points(events)
        marker_positions = {pos for pos, _ in points}
        incumbents = {name: None for name in arms}
        pin_incumbent = None
        for target_ordinal in range(3, len(chapters)):
            history = list(history_blocks(chapters, target_ordinal))
            if len(history) < 2:
                continue
            tail = chapters[target_ordinal - 1]
            known, target = chapters[target_ordinal][:KNOWN], chapters[target_ordinal][KNOWN:]
            query = tuple(tail) + tuple(known)
            step_seed = int.from_bytes(sha256(
                json.dumps([seed, book_id, target_ordinal]).encode()).digest()[:8], 'big')
            slate = _slate_for(history, target_ordinal, query, width, step_seed)
            union = online.merge_union(
                slate, [incumbents[n] for n in arms] + [pin_incumbent])
            losses = [nll(scorer, b, tail, known, target) for b in union]
            none_loss = nll(scorer, None, tail, known, target)
            upd_losses = losses
            if update_loss == 'payload':
                upd_losses = [nll(scorer, b, tail, known, target[:1])
                              for b in union]
            fresh = len(slate)
            correct_pos = latest_decision(points, target_ordinal - 2)
            truth = {
                'book_id': book_id, 'target_ordinal': target_ordinal,
                'is_payoff': target_ordinal in {e['payoff'] for e in events if e['payoff']},
                'revised_before': any(pos < target_ordinal and dv != points[0][1]
                                      for pos, dv in points),
                'correct_pos': correct_pos,
                'correct_in_union': [i for i, b in enumerate(union)
                                     if b.ordinal == correct_pos],
                'stale_in_union': [i for i, b in enumerate(union)
                                   if b.ordinal in marker_positions
                                   and b.ordinal != correct_pos],
                'union_ordinal': [b.ordinal for b in union],
                'none_loss': none_loss,
            }
            truth['need_d'] = (next((e['d'] for e in events
                                     if e['payoff'] == target_ordinal), None)
                               if truth['is_payoff'] else None)
            record = {'truth': truth, 'union_losses': losses, 'arms': {}}
            record['arms']['recent'] = {'choice': 0, 'loss': losses[0]}
            correct_in_union = next((i for i, b in enumerate(union)
                                     if b.ordinal == correct_pos), None)
            oracle_choice = 0 if correct_in_union is None else correct_in_union
            record['arms']['oracle'] = {
                'choice': oracle_choice, 'loss': losses[oracle_choice],
                'had_d_in_union': correct_in_union is not None}
            marker_ids = [i for i, b in enumerate(union) if marker_density(b)]
            if marker_ids:
                pin_choice = max(marker_ids, key=lambda i: union[i].ordinal)
            elif (pin_incumbent is not None
                  and any(b.ordinal == pin_incumbent.ordinal for b in union)):
                pin_choice = next(i for i, b in enumerate(union)
                                  if b.ordinal == pin_incumbent.ordinal)
            else:
                pin_choice = 0
            record['arms']['pin'] = {
                'choice': pin_choice, 'loss': losses[pin_choice],
                'chose_correct': union[pin_choice].ordinal == correct_pos,
                'chose_stale': (union[pin_choice].ordinal in marker_positions
                                and union[pin_choice].ordinal != correct_pos),
            }
            pin_incumbent = union[pin_choice]
            for name, spec in arms.items():
                allowed = online.choice_indices(union, fresh, incumbents[name])
                feats_all = channel_matrix(union, target_ordinal, query,
                                           incumbents[name], spec['channels'])
                feats = feats_all[allowed]
                choice = int((feats @ spec['sel'].w.detach()).argmax())
                gi = allowed[choice]
                record['arms'][name] = {
                    'choice': gi, 'loss': losses[gi],
                    'chose_correct': union[gi].ordinal == correct_pos,
                    'chose_stale': (union[gi].ordinal in marker_positions
                                    and union[gi].ordinal != correct_pos),
                    'had_incumbent': incumbents[name] is not None,
                    'kept': (incumbents[name] is not None
                             and union[gi].ordinal == incumbents[name].ordinal),
                    'weights': spec['sel'].w.detach().tolist(),
                }
                if not spec['frozen']:
                    spec['sel'].update(feats, [upd_losses[i] for i in allowed])
                incumbents[name] = union[gi]
            rows.append(record)
    return rows


def arm_names(rows):
    return list(rows[0]['arms']) if rows else []


def payoff_curve(rows):
    """Load-bearing correctness by event index within each book."""
    by_event = {}
    for row in rows:
        if not row['truth']['is_payoff']:
            continue
        by_event.setdefault(row['truth']['book_id'], []).append(row)
    curve = {}
    for arm in arm_names(rows):
        per_index = {}
        for book_rows in by_event.values():
            for i, row in enumerate(book_rows):
                chosen = row['arms'][arm]['choice']
                hit = (chosen is not None
                       and chosen in row['truth']['correct_in_union'])
                per_index.setdefault(i, []).append(
                    (hit, row['arms'][arm]['loss'], row['union_losses'][0]))
        curve[arm] = [
            {'event_index': i,
             'n': len(v),
             'd_block_rate': mean(h for h, _, _ in v),
             'mean_loss': mean(l for _, l, _ in v),
             'recent_loss': mean(r for _, _, r in v)}
            for i, v in sorted(per_index.items())]
    return curve


def summarize(rows):
    payoff = [r for r in rows if r['truth']['is_payoff']]
    plain = [r for r in rows if not r['truth']['is_payoff']]
    out = {'steps': len(rows), 'payoff_steps': len(payoff)}
    for arm in arm_names(rows):
        chosen_payoff = [r for r in payoff if r['arms'][arm]['choice'] is not None]
        out[arm] = {
            'mean_nll_all': mean(r['arms'][arm]['loss'] for r in rows
                                 if r['arms'][arm]['loss'] is not None),
            'payoff_nll': mean(r['arms'][arm]['loss'] for r in chosen_payoff),
            'payoff_d_rate': mean(
                r['arms'][arm]['choice'] in r['truth']['correct_in_union']
                for r in chosen_payoff),
            'payoff_recent_nll': mean(r['union_losses'][0] for r in chosen_payoff),
            'plain_nll': mean(r['arms'][arm]['loss'] for r in plain
                              if r['arms'][arm]['loss'] is not None),
        }
    out['correct_union_coverage'] = mean(
        bool(r['truth']['correct_in_union']) for r in payoff)
    out['correct_union_coverage_all'] = mean(
        bool(r['truth']['correct_in_union']) for r in rows)
    for arm in arm_names(rows):
        out[f'{arm}_stale_rate'] = mean(
            r['arms'][arm]['choice'] in r['truth']['stale_in_union']
            for r in payoff if r['truth']['stale_in_union']) if any(
            r['truth']['stale_in_union'] for r in payoff) else None
    post = [r for r in payoff if r['truth']['revised_before']]
    out['post_revision_payoffs'] = len(post)
    for arm in arm_names(rows):
        chosen = [r for r in post if r['arms'][arm]['choice'] is not None]
        out[f'{arm}_postrev_d_rate'] = (mean(
            r['arms'][arm]['choice'] in r['truth']['correct_in_union']
            for r in chosen) if chosen else None)
        out[f'{arm}_postrev_nll'] = (mean(
            r['arms'][arm]['loss'] for r in chosen) if chosen else None)
    return out


# ------------------------------------------------------------------ main

def run_sweep(out, *, quick=False):
    """Operator-learnability matrix on one decoder, one book panel.

    Each cell replays the same eval half of the panel; offline arms are fitted
    on measured slates from the first half only (no test-half information).
    """
    rng = random.Random(600223)
    n_eval = 8 if quick else 40
    print('training decoder on synthetic books', flush=True)
    model = train_decoder(
        lambda r: make_book(r, revision=(r.random() < .5)),
        steps=300 if quick else 3000, lr=1e-3, payoff_rate=.65)
    scorer = ToyScorer(model)
    control = marker_probe(model, [make_book(random.Random(600312 + i),
                                            revision=(i % 2 == 0))
                                   for i in range(12)])
    print('control:', control, flush=True)
    table = {}
    presets_dump = {}
    for world, n_events in (('e3', 3), ('e6', 6)):
        books = [make_book(rng, n_events=n_events, revision=(i % 2 == 0))
                 for i in range(n_eval)]
        fit_books, eval_books = books[:n_eval // 2], books[n_eval // 2:]
        recs = collect_slates(fit_books, scorer)
        presets = {
            'off5': (['marker'], fit_offline(recs, ['marker'])),
            'off7': (['marker', 'incumbent', 'marker_x_inc'],
                     fit_offline(recs, ['marker', 'incumbent', 'marker_x_inc'])),
            'off9': (['marker', 'marker_x_rec'],
                     fit_offline(recs, ['marker', 'marker_x_rec'])),
        }
        presets_dump[world] = {
            name: {'channels': ch, 'weights': [float(x) for x in w]}
            for name, (ch, w) in presets.items()}
        for loss_name in ('target', 'payload'):
            key = f'{world}/{loss_name}'
            rows = replay_books(eval_books, scorer, update_loss=loss_name,
                                presets=presets)
            table[key] = summarize(rows)
            table[key]['eval_books'] = len(eval_books)
            table[key]['eval_revision_books'] = sum(
                any(e.get('revision') for e in evs) for _, evs in eval_books)
            print(key, {a: round(table[key][a]['payoff_d_rate'], 3)
                        for a in arm_names(rows)}, flush=True)
    out.mkdir(parents=True, exist_ok=False)
    with (out / 'sweep.json').open('w', encoding='utf-8') as fh:
        json.dump({'schema': 'specimen-handoff-sweep/1',
                   'control': control, 'presets': presets_dump,
                   'table': table}, fh, ensure_ascii=False, indent=2,
                  allow_nan=False)
        fh.write('\n')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--quick', action='store_true', help='small panel for smoke')
    ap.add_argument('--sweep', action='store_true',
                    help='operator-learnability matrix instead of single run')
    args = ap.parse_args()
    if args.sweep:
        run_sweep(args.out, quick=args.quick)
        return
    rng = random.Random(600223)
    n_eval = 8 if args.quick else 30
    eval_books = [make_book(rng, revision=(i % 2 == 0)) for i in range(n_eval)]
    out = args.out
    out.mkdir(parents=True, exist_ok=False)

    print('training decoder on synthetic books', flush=True)
    stream_rng = random.Random(600311)
    probe_rng = random.Random(600312)
    probe_books = [make_book(probe_rng, revision=(i % 2 == 0))
                   for i in range(12)]
    model = train_decoder(
        lambda r: make_book(r, revision=(r.random() < .5)),
        steps=300 if args.quick else 3000, lr=1e-3, payoff_rate=.65,
        probe=lambda m: marker_probe(m, probe_books),
        probe_every=250)
    scorer = ToyScorer(model)

    # Control: does the trained model actually use D? (payload NLL by slot type)
    control = marker_probe(model, eval_books[:12])
    print('control:', control, flush=True)

    rows = replay_books(eval_books, scorer)
    summary = summarize(rows)
    curve = payoff_curve(rows)
    study = {
        'schema': 'specimen-handoff/2',
        'vocab': VOCAB, 'ch_len': CH_LEN, 'known': KNOWN,
        'decoder_stream': 'fresh book per sample, half with revision',
        'eval_books': n_eval,
        'eval_revision_books': sum(
            any(e.get('revision') for e in evs) for _, evs in eval_books),
        'decoder_control': control,
        'control_meaning': ('Payload-token NLL by slot type. correct < none means the '
                            'decoder reads the slot marker; stale > none means an '
                            'outdated decision is actively harmful (inertia cost).'),
        'summary': summary, 'payoff_curve': curve,
        'rows': rows if args.quick else 'steps.jsonl',
    }
    with (out / 'steps.jsonl').open('w', encoding='utf-8') as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + '\n')
    with (out / 'study.json').open('w', encoding='utf-8') as fh:
        json.dump(study, fh, ensure_ascii=False, indent=2, allow_nan=False)
        fh.write('\n')
    print(json.dumps({'control': control, 'summary': summary}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
