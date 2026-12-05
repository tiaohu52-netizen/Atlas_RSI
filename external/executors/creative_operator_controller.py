"""Compare fitted insertion scores under one grammar-constrained r7 decoder."""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random

import torch

from . import creative_operator_specimen as study
from . import specimen_creative as r7


class TracedAuthor(r7.Author):
    """Expose occurrence labels from the existing author process during training."""

    def realized_beats(self, rng, outline):
        self.events = []
        beats = []
        for i, anchor in enumerate(outline):
            for side, rules in (("before", self.insert_before), ("after", self.insert_after)):
                for beat, p in rules.get(anchor, ()):
                    if rng.random() < p:
                        self.events.append((i, side, beat))
                        beats.append(beat)
                if side == "before":
                    beats.append(anchor)
        return beats


def observed_corpus(rng, author, names, count, mark):
    traced = TracedAuthor(**vars(author))
    corpus = []
    for _ in range(count):
        name_set, outline = r7.make_outline(rng, names)
        tokens, roles, skeleton, ctx = traced.chapter(rng, outline, name_set, mark_inserts=mark)
        corpus.append({"tokens": tokens, "roles": roles, "skeleton": skeleton, "ctx": ctx,
                       "outline": outline, "names": name_set, "events": tuple(traced.events)})
    return corpus


def fit_scores(books, generic):
    def counts(rows):
        exposure = Counter(anchor for row in rows for anchor in row["outline"])
        events = Counter((row["outline"][i], side, beat) for row in rows for i, side, beat in row["events"])
        return exposure, events

    book_exposure, book_counts = counts(books)
    generic_exposure, generic_counts = counts(generic)
    support = sorted(book_counts)
    pool_count, pool_exposure = Counter(), Counter()
    for anchor, side, beat in support:
        pool_count[beat] += book_counts[anchor, side, beat]
        pool_exposure[beat] += book_exposure[anchor]
    estimates = {arm: {} for arm in ("generic", "pooled", "location")}
    trace = []
    for anchor, side, beat in support:
        key = anchor, side, beat
        samples = {"generic": (generic_counts[key], generic_exposure[anchor]),
                   "pooled": (pool_count[beat], pool_exposure[beat]),
                   "location": (book_counts[key], book_exposure[anchor])}
        for arm, (observed, n) in samples.items():
            estimates[arm][key] = (observed + 0.5) / (n + 1)
        trace.append({"event": key, "counts": samples, "p": {arm: vals[key] for arm, vals in estimates.items()}})
    return estimates, trace


def choose_events(outline, estimates, rng):
    plan, events = [], []
    for i, anchor in enumerate(outline):
        for side in ("before", "after"):
            for (condition, direction, beat), p in estimates.items():
                if (condition, direction) == (anchor, side) and rng.random() < p:
                    events.append((i, side, beat))
                    plan.append((beat, beat not in outline))
            if side == "before":
                plan.append((anchor, False))
    return plan, events


def syntax(plan):
    """Yield allowed IDs and receive the actual token chosen by the decoder."""
    eos = r7.T["EOS"]
    say, q_open, q_close = (r7.T[t] for t in ("SAY", "Q_open", "Q_close"))
    scenes = tuple(r7.SC.values())

    def leading(i):
        if i == len(plan):
            return (eos,)
        beat, marked = plan[i]
        return (r7.INS_TOK[beat],) if marked else scenes

    lead = None
    for i, (beat, marked) in enumerate(plan):
        if lead is None:
            lead = yield leading(i)
        scene = (yield scenes) if marked else lead
        front = False
        if scene == r7.SC["dial"]:
            opener = yield (q_open, say)
            front = opener == say
            if front:
                yield (q_open,)
        subject = yield r7.SUBJ
        if subject == r7.T["SUBJ_name"]:
            yield r7.NAMES_ALL
        yield r7.CN
        yield r7.MOD
        yield r7.BEAT_CONTENT[beat]
        yield r7.FILLERS
        for _ in range(3):
            token = yield (*r7.FILLERS, *r7.PART)
            if token in r7.P_SET:
                break
        else:
            yield r7.PART
        yield r7.END
        lead = None
        if scene == r7.SC["dial"]:
            yield (q_close,)
            if not front:
                lead = yield (say, *leading(i + 1))
                if lead == say:
                    lead = None
    if lead is None:
        yield (eos,)


@torch.no_grad()
def decode(model, prompts, plans, seed):
    rng = torch.Generator().manual_seed(seed)
    rules = [syntax(plan) for plan in plans]
    allowed = [next(rule) for rule in rules]
    sequences = [list(prompt) for prompt in prompts]
    total_logprob, sampled = 0.0, 0
    while any(a is not None for a in allowed):
        live = [i for i, a in enumerate(allowed) if a is not None]
        ids = torch.full((len(live), max(len(sequences[i]) for i in live)), r7.T["PAD"], dtype=torch.long)
        for row, i in enumerate(live):
            ids[row, :len(sequences[i])] = torch.tensor(sequences[i])
        endings = [len(sequences[i]) - 1 for i in live]
        logits = model(ids).logits[torch.arange(len(live)), endings].float()
        uniforms = torch.rand(len(rules), generator=rng)
        for row, i in enumerate(live):
            options = allowed[i]
            cdf = logits[row, list(options)].softmax(0).cumsum(0)
            choice = min(int(torch.searchsorted(cdf, uniforms[i])), len(options) - 1)
            token = options[choice]
            total_logprob += float(logits[row].log_softmax(0)[token])
            sampled += 1
            sequences[i].append(token)
            try:
                allowed[i] = rules[i].send(token)
            except StopIteration:
                allowed[i] = None
    return [s[len(p):] for s, p in zip(sequences, prompts)], total_logprob, sampled


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    args = parser.parse_args()
    previous = json.loads(args.study.read_text(encoding="utf-8"))
    settings = argparse.Namespace(**previous["recipe"])
    torch.set_num_threads(settings.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    rng = random.Random(previous["data_seed"])
    book, generic = r7.author_book(), r7.author_generic()
    counts = previous["data_counts"]
    parent_data = r7.build_corpus(rng, generic, r7.NAMES_ALL, counts["pretrain"])
    r7.build_corpus(rng, generic, r7.NAMES_ALL, counts["generic_holdout"])
    original = observed_corpus(rng, book, r7.NAMES_ALL[:3], counts["book"], mark=True)
    corpus = [r7.remap_names(ex, r7.NAMES_ALL, rng) for ex in original]
    replay = [{**ex, "slots_off": True, "dist_author": generic} for ex in
              observed_corpus(rng, generic, r7.NAMES_ALL, counts["replay"], mark=True)]
    estimates, fit = fit_scores(corpus, replay)
    grams = {gram for ex in (*original, *corpus) for gram in
             r7.ngrams(ex["tokens"][ex["tokens"].index(r7.T["O2T"]) + 1:])}
    seed = settings.seeds[0]
    model = r7.build_model(seed).float()
    pretrain = r7.train(model, parent_data, settings.pretrain_steps, settings.batch, 0.005,
                        random.Random(seed + 300), log_every=30)
    dist = study.train_dist(model, corpus, replay, book, settings, seed + 400)
    if previous["seeds"][str(seed)]["stage_training"] != dist or previous["seeds"][str(seed)]["pretrain"] != pretrain:
        raise RuntimeError("the re-created stage-one training trace differs")
    model.eval()
    data = [ex for ex in previous["audit"] for _ in range(8)]
    prompts = [r7.prompt_of(names, outline) for names, outline in data]
    report = {"stage_seed": seed, "panel_draws": 8, "plan_seed": 842719, "decode_seed": 411125,
              "study_sha256": sha256(args.study.read_bytes()).hexdigest(),
              "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(), "fit": fit, "arms": {}}
    for arm, probs in estimates.items():
        plan_rng = random.Random(report["plan_seed"])
        intentions = [choose_events(outline, probs, plan_rng) for _, outline in data]
        completed, logprob, scored = [], 0.0, 0
        for i in range(0, len(data), 32):
            texts, lp, n = decode(model, prompts[i:i + 32], [p for p, _ in intentions[i:i + 32]], report["decode_seed"] + i)
            completed.extend(texts)
            logprob += lp
            scored += n
        records = [study.position_readout(text, outline, book) for text, (_, outline) in zip(completed, data)]
        decision_counts = Counter()
        for ((_, intended), rec) in zip(intentions, records):
            for e in rec["events"]:
                planned = int((e["index"], e["side"], e["beat"]) in intended)
                decision_counts[planned, e["present"]] += 1
        names_seen = [(tok, names) for text, (names, _) in zip(completed, data) for tok in text if tok in r7.NAME_SET]
        report["arms"][arm] = {
            "position": study.position_summary(records),
            "intent_to_implementation": [{"intent": actual, "observed": observed, "count": n}
                                         for (actual, observed), n in decision_counts.items()],
            "r7_metrics": r7.evaluate_texts(completed, [o for _, o in data], book, set(r7.NAMES_ALL[:3]), grams),
            "out_of_prompt_names": [sum(tok not in names for tok, names in names_seen), len(names_seen)],
            "unmasked_model_nll_on_emissions": -logprob / scored,
            "samples": [{"prompt_index": i // 8, "draw": i % 8, "intent": intended, "tokens": text, "readout": row}
                        for i, ((_, intended), text, row) in enumerate(zip(intentions, completed, records))]}
        print(f"{arm}: {report['arms'][arm]['position']['identified_mae']:.4f}", flush=True)
    args.study.with_name("controller.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
