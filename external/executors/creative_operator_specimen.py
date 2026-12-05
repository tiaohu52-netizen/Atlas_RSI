"""Measure and train on implemented insertion placement in the existing r7 specimen."""

from __future__ import annotations

import argparse
from collections import defaultdict
from copy import deepcopy
from dataclasses import asdict, dataclass
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import random
import time

import torch
import torch.nn.functional as F

from . import specimen_creative as r7


@dataclass(frozen=True)
class Content:
    beats: tuple[str | None, ...]
    closed: bool
    malformed: int
    marks: int
    supported_marks: int

    @property
    def format_ok(self):
        return self.closed and bool(self.beats) and self.malformed == 0 and self.marks == self.supported_marks


def read_content(tokens):
    """Recover only complete r7 sentences with one leading dedicated content token."""
    beats, malformed, marks, supported = [], 0, 0, 0
    marker = None
    limits = r7.SC_SET | r7.INS_SET | {r7.T["EOS"]}
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if token == r7.T["EOS"]:
            break
        if token in r7.INS_SET:
            marks += 1
            marker = r7.INS_BEAT[token]
            i += 1
            continue
        end = i + 1
        while end < len(tokens) and tokens[end] not in limits:
            end += 1
        span = tokens[i:end]
        recs, errors, echoes = r7.parse_text(span)
        content = [t for t in span if t in r7.CONTENT_SET]
        beat = None
        if len(recs) == 1 and not errors and not echoes:
            rec = recs[0]
            if rec["len"] in r7.LENGTHS and len(rec["beat_toks"]) == 1 and content[0] in r7.CONTENT_OF:
                beat = r7.CONTENT_OF[content[0]]
        malformed += beat is None
        supported += marker is not None and marker == beat
        beats.append(beat)
        marker = None
        i = end
    return Content(tuple(beats), i == len(tokens) - 1 and tokens[i] == r7.T["EOS"], malformed, marks, supported)


def anchor_alignments(outline, beats, limit=128):
    """Maximize anchored occurrences, then matched sentences. Keep ties up to limit."""
    max_length = 3  # the existing r7 Author.chapter has one to three sentences per beat

    def candidates(anchor, start):
        beat = outline[anchor]
        yield None, start, (0, 0)
        for left in range(start, len(beats)):
            for right in range(left, min(left + max_length, len(beats))):
                if beats[right] != beat:
                    break
                yield (left, right + 1), right + 1, (1, right + 1 - left)

    @lru_cache(maxsize=None)
    def best(anchor, start):
        if anchor == len(outline):
            return (0, 0), ((),), False
        optimum, paths, truncated = (-1, -1), [], False
        for matched, end, current in candidates(anchor, start):
            tail, branches, branch_truncated = best(anchor + 1, end)
            score = (current[0] + tail[0], current[1] + tail[1])
            if score < optimum:
                continue
            if score > optimum:
                optimum, paths, truncated = score, [], False
            room = limit - len(paths)
            paths.extend((matched, *branch) for branch in branches[:room])
            truncated |= branch_truncated or len(branches) > room
        return optimum, tuple(paths), truncated

    score, paths, truncated = best(0, 0)
    return score[0], paths, truncated


def gap_assignments(gap, left, right):
    """Place supported after/before events at the two edges of an observed gap."""

    def alternatives(rules, observed):
        options = [(None, 0)]
        for beat, _ in rules:
            for size in range(1, min(3, len(observed)) + 1):
                if observed[size - 1] != beat:
                    break
                options.append((beat, size))
        return options

    allocations = [((a, b), na + nb)
                   for a, na in alternatives(left, gap)
                   for b, nb in alternatives(right, gap[::-1]) if na + nb <= len(gap)]
    best = max(covered for _, covered in allocations)
    return [pair for pair, covered in allocations if covered == best], sum(b is not None for b in gap) - best


def position_readout(text, outline, author):
    content = read_content(text)
    covered, alignments, truncated = anchor_alignments(outline, content.beats)
    events = [(i, side, beat, p)
              for i, anchor in enumerate(outline)
              for side, rules in (("before", author.insert_before), ("after", author.insert_after))
              for beat, p in rules.get(anchor, ()) if p > 0]
    possibilities = defaultdict(set)
    alternatives = []
    if not truncated:
        for alignment in alignments:
            extra = 0
            for right in range(len(outline) + 1):
                left = right - 1
                start = alignment[left] if left >= 0 else (0, 0)
                stop = alignment[right] if right < len(outline) else (
                    (len(content.beats), len(content.beats)) if content.closed else None)
                nearby = [(i, side, beat) for i, side, beat, _ in events
                          if (i == left and side == "after") or (i == right and side == "before")]
                if start is None or stop is None:
                    for event in nearby:
                        possibilities[event].add(None)
                    continue
                anchors = outline[max(0, left):right + 1]
                after = [(beat, 1) for i, side, beat in nearby if side == "after"]
                before = [(beat, 1) for i, side, beat in nearby if side == "before"]
                assignments, unused = gap_assignments(content.beats[start[1]:stop[0]], after, before)
                extra += unused
                for i, side, beat in nearby:
                    values = possibilities[i, side, beat]
                    if beat in anchors:
                        values.add(None)
                    else:
                        values.update(int(pair[side == "before"] == beat) for pair in assignments)
            alternatives.append(extra)
    readings = []
    for i, side, beat, p in events:
        seen = possibilities[i, side, beat]
        value = next(iter(seen)) if len(seen) == 1 else None
        readings.append({"index": i, "anchor": outline[i], "side": side, "beat": beat,
                         "target": p, "present": value})
    return {"content": asdict(content), "format_ok": content.format_ok, "covered": covered,
            "prescribed": len(outline), "assignments": len(alignments), "limit_hit": truncated,
            "unsupported_sentences_lower": min(alternatives) if alternatives else None,
            "events": readings}


def position_summary(rows):
    values = defaultdict(list)
    for row in rows:
        for event in row["events"]:
            key = event["anchor"], event["side"], event["beat"], event["target"]
            values[key].append(event["present"])
    details = []
    for (anchor, side, beat, p), group in sorted(values.items()):
        yes, no, unknown = group.count(1), group.count(0), group.count(None)
        n = len(group)
        lower, upper = yes / n, (yes + unknown) / n
        empirical = yes / (yes + no) if yes + no else None
        details.append({"anchor": anchor, "side": side, "beat": beat, "target": p,
                        "yes": yes, "no": no, "unknown": unknown, "total": n,
                        "identified_rate": empirical, "rate_bounds": [lower, upper],
                        "identified_abs_error": abs(empirical - p) if empirical is not None else None,
                        "min_abs_error": max(0, lower - p, p - upper),
                        "max_abs_error": max(abs(lower - p), abs(upper - p))})
    known = sum(g["yes"] + g["no"] for g in details)
    opportunities = sum(g["total"] for g in details)
    return {"per_rule": details, "opportunities": opportunities,
            "identified": known, "present": sum(g["yes"] for g in details),
            "identified_rate": known / opportunities if opportunities else None,
            "identified_mae": sum((g["yes"] + g["no"]) * (g["identified_abs_error"] or 0) for g in details) / known if known else None,
            "mae_bounds": [sum(g["total"] * g[key] for g in details) / opportunities
                           for key in ("min_abs_error", "max_abs_error")] if opportunities else None,
            "coverage": sum(row["covered"] for row in rows) / sum(row["prescribed"] for row in rows),
            "strict_format": sum(row["format_ok"] for row in rows) / len(rows),
            "closed": sum(row["content"]["closed"] for row in rows) / len(rows),
            "unsupported_sentences_lower": sum(row["unsupported_sentences_lower"] or 0 for row in rows),
            "valid_sentences": sum(sum(b is not None for b in row["content"]["beats"]) for row in rows),
            "marker_precision": sum(row["content"]["supported_marks"] for row in rows) /
            max(1, sum(row["content"]["marks"] for row in rows)),
            "alignment_limit": sum(row["limit_hit"] for row in rows)}


def legacy_insertion_term(text, outline, author):
    prescribed = set(outline)
    found = {r7.CONTENT_OF[t] for t in text if t in r7.CONTENT_OF and r7.CONTENT_OF[t] not in prescribed}
    found |= {r7.INS_BEAT[t] for t in text if t in r7.INS_SET and r7.INS_BEAT[t] not in prescribed}
    exp = r7.expected_inserts(author, outline)
    return 2.0 * len(found & exp.keys()) / len(exp) - 0.8 * len(found - exp.keys()) if exp else 0.0


def location_rewards(rows):
    """Leave-one-draw-out squared calibration reward plus missingness/extra costs."""
    scores = [0.0] * len(rows)
    residuals = []
    for row in rows:
        residuals.append([e["present"] - e["target"] if e["present"] is not None else 0.0
                          for e in row["events"]])
    totals = [sum(values) for values in zip(*residuals)]
    for k, (row, local) in enumerate(zip(rows, residuals)):
        pair_term = sum(value * (total - value) for value, total in zip(local, totals)) / (len(rows) - 1)
        unknown = sum(e["present"] is None for e in row["events"])
        scores[k] = -(4 * pair_term + unknown) / max(1, len(local))
        scores[k] -= (row["unsupported_sentences_lower"] or 0) / row["prescribed"]
    return scores


def dist_loss(model, ids, weights, soft):
    """Batch r7's independent soft cross-entropies by slot width."""
    logits = model(ids).logits[:, :-1, :].float()
    targets = ids[:, 1:]
    hard = F.cross_entropy(logits.flatten(0, 1), targets.flatten(), reduction="none").reshape_as(targets)
    total = (hard.double() * weights).sum()
    groups = defaultdict(list)
    for entry in soft:
        groups[len(entry[2])].append(entry)
    for group in groups.values():
        i, j, options, probs = zip(*group)
        rows = logits[list(i), list(j)].gather(1, torch.tensor(options))
        total = total - (F.log_softmax(rows, dim=-1) * torch.tensor(probs)).sum().double()
    return total / (weights.sum() + len(soft)).clamp(min=1.0)


@torch.no_grad()
def generate_batch(model, prompts, cap, seed):
    rng = torch.Generator().manual_seed(seed)
    sizes = torch.tensor([len(p) for p in prompts])
    current = sizes.clone()
    ids = torch.full((len(prompts), int(sizes.max()) + cap), r7.T["PAD"], dtype=torch.long)
    for i, prompt in enumerate(prompts):
        ids[i, :len(prompt)] = torch.tensor(prompt)
    rows = torch.arange(len(prompts))
    live = torch.ones_like(current, dtype=torch.bool)
    for step in range(cap):
        logits = model(ids[:, :int(sizes.max()) + step]).logits[rows, current - 1].float()
        picked = torch.multinomial(logits.softmax(-1), 1, generator=rng).squeeze(1)
        ids[rows[live], current[live]] = picked[live]
        current += live
        live &= picked.ne(r7.T["EOS"])
        if not live.any():
            break
    return [ids[i, sizes[i]:current[i]].tolist() for i in rows]


def train_dist(model, corpus, replay, book, args, seed):
    opt = torch.optim.Adam(model.parameters(), lr=0.005)
    rng = random.Random(seed)
    trace = []
    for step in range(args.dist_steps):
        batch = rng.sample(corpus, args.batch) + rng.sample(replay, args.batch // 3)
        loss = dist_loss(model, *r7.batchify_dist(batch, book, floor=0.3))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 20 == 0 or step + 1 == args.dist_steps:
            trace.append({"step": step, "loss": float(loss.detach())})
    return trace


def rollout(model, ref, corpus, book, grams, args, seed, use_location):
    opt = torch.optim.Adam(model.parameters(), lr=0.002)
    rng = random.Random(seed)
    trace = []
    for step in range(args.rollout_steps):
        picked = rng.sample(corpus, args.per_step)
        entries = [ex for ex in picked for _ in range(args.draws)]
        prompts = [r7.prompt_of(ex["names"], ex["outline"]) for ex in entries]
        generated = generate_batch(model, prompts, args.cap, seed + step)
        rewards, location_rows = [], []
        for text, ex in zip(generated, entries):
            score = r7.reward_of(text, ex["outline"], set(ex["names"]), book, grams)
            if use_location:
                if r7.parse_text(text)[0]:
                    score -= legacy_insertion_term(text, ex["outline"], book)
                location_rows.append(position_readout(text, ex["outline"], book))
            rewards.append(score)
        if use_location:
            for lo in range(0, len(rewards), args.draws):
                for i, value in enumerate(location_rewards(location_rows[lo:lo + args.draws]), lo):
                    rewards[i] += value
        mean = sum(rewards) / len(rewards)
        losses, kl = [], []
        for prompt, text, reward in zip(prompts, generated, rewards):
            if len(text) < 4:
                continue
            trajectory = prompt + text
            losses.append(-(reward - mean) * r7.seq_logprob_from(model, trajectory, len(prompt)) / len(text))
            kl.append(r7.traj_kl(model, ref, trajectory, len(prompt)))
        if kl:
            losses.append(torch.stack(kl).mean())
        anchor = rng.sample(corpus, args.per_step)
        losses.append(0.2 * dist_loss(model, *r7.batchify_dist(anchor, book, floor=0.3)))
        loss = torch.stack(losses).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        trace.append({"step": step, "reward": mean, "min": min(rewards), "max": max(rewards),
                      "loss": float(loss.detach()), "sampled_tokens": sum(map(len, generated))})
    return trace


def evaluate(model, audit, book, generic, grams, generic_holdout, args, seed):
    entries = [ex for ex in audit for _ in range(args.audit_draws)]
    generations = []
    for i in range(0, len(entries), 24):
        prompts = [r7.prompt_of(names, outline) for names, outline in entries[i:i + 24]]
        generations += generate_batch(model, prompts, args.cap, seed + i)
    records = [position_readout(text, outline, book) for text, (_, outline) in zip(generations, entries)]
    outside_names = sum(tok in r7.NAME_SET and tok not in names
                        for text, (names, _) in zip(generations, entries) for tok in text)
    all_names = sum(tok in r7.NAME_SET for text in generations for tok in text)
    summary = position_summary(records)
    summary["out_of_prompt_names"] = {"outside": outside_names, "total": all_names}
    return {"position": summary,
            "r7_metrics": r7.evaluate_texts(generations, [o for _, o in entries], book, set(r7.NAMES_ALL[:3]), grams),
            "style_probes": {scene: r7.probe_acceptable(model, book, generic, scene) for scene in ("narr", "inner")},
            "generic_nll": r7.nll_on(model, generic_holdout),
            "samples": [{"prompt_index": i // args.audit_draws, "draw": i % args.audit_draws,
                         "tokens": gen, "readout": row}
                        for i, (gen, row) in enumerate(zip(generations, records))]}


def calibrate(book, seed):
    rng = random.Random(seed)
    names = r7.NAMES_ALL[3:6]
    outline = ["meet", "talk", "act", "fight", "reveal"]
    samples = []
    for _ in range(1000):
        tokens, _, _, _ = book.chapter(rng, outline, names)
        samples.append(position_readout(tokens[tokens.index(r7.T["O2T"]) + 1:], outline, book))
    rng = random.Random(seed)
    original = ["meet", "fight"]
    sent = {beat: book.sentence(rng, "narr", beat, names)[0] for beat in ["meet", "fight", "sense"]}
    cases = {"at_anchors": sent["meet"] + sent["sense"] + sent["fight"] + sent["sense"],
             "moved_to_start": sent["sense"] + sent["meet"] + sent["fight"],
             "markers_only": [r7.INS_TOK["sense"]] + sent["meet"] + [r7.INS_TOK["sense"]] + sent["fight"]}
    for label, tokens in cases.items():
        text = tokens + [r7.T["EOS"]]
        cases[label] = {"tokens": text, "position": position_readout(text, original, book),
                        "legacy_insert_l1": r7.evaluate_texts([text], [original], book, set())["insert_l1"]}
    return {"seed": seed, "draws": len(samples), "outline": outline,
            "author_samples": position_summary(samples), "counterexample_outline": original,
            "counterexamples": cases}


def run(args):
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    book, generic = r7.author_book(), r7.author_generic()
    rng = random.Random(20261123)
    parent_data = r7.build_corpus(rng, generic, r7.NAMES_ALL, 160)
    generic_holdout = r7.build_corpus(rng, generic, r7.NAMES_ALL, 16)
    original_book = r7.build_corpus(rng, book, r7.NAMES_ALL[:3], 144, mark=True)
    corpus = [r7.remap_names(ex, r7.NAMES_ALL, rng) for ex in original_book]
    replay = [{**ex, "slots_off": True, "dist_author": generic} for ex in
              r7.build_corpus(rng, generic, r7.NAMES_ALL, 160, mark=True)]
    grams = {gram for ex in (*original_book, *corpus) for gram in
             r7.ngrams(ex["tokens"][ex["tokens"].index(r7.T["O2T"]) + 1:])}
    training_outlines = {tuple(ex["outline"]) for ex in (*parent_data, *corpus, *replay)}
    audit = []
    while len(audit) < args.audit:
        names, outline = r7.make_outline(rng, r7.NAMES_ALL[3:6])
        if tuple(outline) not in training_outlines:
            audit.append((names, outline))
            training_outlines.add(tuple(outline))
    source_files = [Path(__file__), Path(r7.__file__), Path(__file__).parents[2] / "atlas_runtime/synth.py"]
    report = {"recipe": {k: v for k, v in vars(args).items() if k != "out"},
              "torch": str(torch.__version__), "device": "cpu", "dtype": "float32",
              "model": "dense_toy(vocab=90,h=48,layers=2,heads=2,kv=2)",
              "data_seed": 20261123, "data_counts": {"pretrain": len(parent_data), "book": len(corpus),
                                                        "replay": len(replay), "generic_holdout": len(generic_holdout)},
              "source_sha256": {p.name: sha256(p.read_bytes()).hexdigest() for p in source_files},
              "vocab": r7.T, "audit": audit, "calibration": calibrate(book, 7651), "seeds": {}}
    args.out.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        t0 = time.perf_counter()
        parent = r7.build_model(seed).float()
        pretrain = r7.train(parent, parent_data, args.pretrain_steps, args.batch, 0.005,
                            random.Random(seed + 300), log_every=30)
        print(f"[{seed}] parent trained: {time.perf_counter() - t0:.1f}s", flush=True)
        stage1 = deepcopy(parent)
        dist = train_dist(stage1, corpus, replay, book, args, seed + 400)
        ref = deepcopy(stage1).eval().requires_grad_(False)
        print(f"[{seed}] shared stage trained: {time.perf_counter() - t0:.1f}s", flush=True)
        arm_reports = {}
        for name, model in (("parent", parent), ("stage1", stage1), ("legacy", deepcopy(stage1)),
                            ("location", deepcopy(stage1))):
            trace = None
            if name in {"legacy", "location"}:
                trace = rollout(model, ref, corpus, book, grams, args, seed + 500, name == "location")
            model.eval()
            arm_reports[name] = evaluate(model, audit, book, generic, grams, generic_holdout, args, seed + 600)
            arm_reports[name]["rollout"] = trace
            print(f"[{seed}] {name} evaluated: {time.perf_counter() - t0:.1f}s", flush=True)
        report["seeds"][str(seed)] = {"pretrain": pretrain, "stage_training": dist, "arms": arm_reports,
                                       "wall_seconds": time.perf_counter() - t0}
        (args.out / "study.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 19])
    parser.add_argument("--threads", type=int, choices=(1, 2), default=1)
    parser.add_argument("--pretrain-steps", type=int, default=240)
    parser.add_argument("--dist-steps", type=int, default=130)
    parser.add_argument("--rollout-steps", type=int, default=18)
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--draws", type=int, default=4)
    parser.add_argument("--per-step", type=int, default=3)
    parser.add_argument("--audit", type=int, default=30)
    parser.add_argument("--audit-draws", type=int, default=4)
    parser.add_argument("--cap", type=int, default=150)
    args = parser.parse_args()
    if args.draws < 2 or not 1 <= args.per_step <= 144 or not 1 <= args.batch <= 144:
        parser.error("use at least two rollout draws and sample within corpus sizes")
    if min(args.pretrain_steps, args.dist_steps, args.rollout_steps, args.audit, args.audit_draws, args.cap) < 1:
        parser.error("step counts and evaluation sizes must be positive")
    run(args)


if __name__ == "__main__":
    main()
