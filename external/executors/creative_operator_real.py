"""A book-held-out comparison of bounded output operators on human prose.

Run with -m external.executors.creative_operator_real --help. The dev phase
freezes the decision and hashes the code, panel, checkpoint and readouts.
The test phase checks those bindings before running any held-out inference.
"""

import argparse
import hashlib
import itertools
import json
import random
import re
import statistics as stats
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
import transformers
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from .creative_decision_study import Readout, encoded_prompt, file_digest


ARMS = {"hard": None, "group_floor": 0.0, "group_floor_kl1": 1.0, "group_floor_kl4": 4.0}
GROUPS = ("linebreak", "quote", "sentence_end", "clause_break", "other_punctuation",
          "one_han", "two_han", "many_han", "other", "control")
STRUCTURE = 5
HAN = re.compile(r"[\u3400-\u9fff]+")
MARKS = "。！？!?…"
QUOTES = "“”‘’「」『』\""
CLAUSES = "，、；：,;:"
OTHER_PUNCTUATION = "（）()【】[]《》〈〉—-·/\\『』~～."
CAP = 2.0
HARD_FLOOR = 0.30
PRIOR_POSITIONS = 160
DEV_GUARDS = {"nll": .05, "structure_nll": .10, "group_brier": .01,
              "repeat_4gram": .05, "new_train_copy_12gram": .03, "han_fraction": .10}
MIN_GAIN = .01


def dump(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def group_of(piece, is_special=False):
    if is_special:
        return 9
    for group, marks in enumerate(("\n\r", QUOTES, MARKS, CLAUSES, OTHER_PUNCTUATION)):
        if any(mark in piece for mark in marks):
            return group
    piece = piece.strip()
    if HAN.fullmatch(piece):
        return 4 + min(3, len(piece))
    return 8


def local_cues(pieces):
    dialogue = False
    previous = -1
    cues = []
    for piece in pieces:
        cues.append((dialogue, previous))
        for char in piece:
            if char in '“「『':
                dialogue = True
            elif char in '”」』':
                dialogue = False
            elif char == '"':
                dialogue = not dialogue
        group = group_of(piece)
        previous = group if group < STRUCTURE else STRUCTURE
    return cues


def prefix_with(tokenizer, prompt, context, limit):
    if not context or prompt.count(context) != 1:
        raise ValueError("Context must occur uniquely and literally in the supplied prompt")
    shell = encoded_prompt(tokenizer, [{"role": "user", "content": ""}])
    original = tokenizer.encode(prompt, add_special_tokens=False)
    content_budget = limit - len(shell) - 2
    start, end = prompt.split(context)
    fragments = [tokenizer.encode(part, add_special_tokens=False) for part in (start, context, end)]
    before, passage, after = fragments
    kept_before = max(0, content_budget - len(passage) - len(after))
    if len(original) <= content_budget:
        visible = prompt
    elif len(passage) + len(after) > content_budget:
        raise ValueError("Context and prompt suffix exceed budget")
    else:
        # Crop only the first field, retaining the full randomized condition and suffix.
        visible = tokenizer.decode(before[-kept_before:] if kept_before else [],
                                   skip_special_tokens=False) + context + end
    tokens = encoded_prompt(tokenizer, [{"role": "user", "content": visible}])
    if len(tokens) > limit:
        raise ValueError("Tokenized prompt exceeded the predeclared budget")
    return tokens, visible, len(original) > content_budget


@dataclass
class Row:
    id: str
    book: str
    chapter: str
    prompt: str
    context: str
    target: str
    anchors: tuple
    prefix: list
    visible: str
    clipped_prompt: bool
    answer: list
    offsets: list
    cues: list


def make_rows(tokenizer, raw, args):
    out = []
    for item in raw:
        prefix, visible, clipped = prefix_with(tokenizer, item["prompt"], item["context"], args.prompt_tokens)
        answer = tokenizer(item["target"], return_offsets_mapping=True, add_special_tokens=False)
        ids = answer["input_ids"][:args.answer_tokens]
        if not ids:
            raise ValueError(f"Empty target: {item['id']}")
        offsets = answer["offset_mapping"][:len(ids)]
        pieces = [item["target"][start:end] for start, end in offsets]
        out.append(Row(item["id"], item["book"], str(item["chapter"]), item["prompt"], item["context"],
                       item["target"], tuple(item.get("anchors", ())), prefix, visible, clipped, ids,
                       offsets, local_cues(pieces)))
    return out


def by_book(rows):
    grouped = defaultdict(list)
    for row in sorted(rows, key=lambda r: r.id):
        grouped[row.book].append(row)
    return dict(sorted(grouped.items()))


def pair_rows(rows):
    return [pair for book_rows in by_book(rows).values()
            for pair in itertools.pairwise(book_rows)]


def anchor_indices(row, sibling, visible):
    excerpt = row.target[:row.offsets[-1][1]]
    sources = [row.context, visible]
    forbidden = [row.visible.replace(row.context, "", 1), sibling.context, sibling.target]
    common = {run[i:i + length] for run in HAN.findall(excerpt) for length in range(3, 7)
              for i in range(len(run) - length + 1)}
    annotated = set(row.anchors)
    accepted = []
    indices = set()
    for value in sorted(common | annotated, key=lambda v: (v not in annotated, -len(v), v)):
        key = value.strip()
        if len(key) < 2 or any(key not in source for source in sources) or any(key in x for x in forbidden):
            continue
        match = excerpt.find(key)
        if match < 0:
            continue
        hits = {i for i, (a, b) in enumerate(row.offsets) if a < match + len(key) and b > match}
        if hits & indices:
            continue
        indices |= hits
        accepted.append({"text": key, "indices": sorted(hits), "annotated": value in annotated})
    return accepted


@dataclass
class Observation:
    hidden: torch.Tensor
    selected: torch.Tensor
    other: torch.Tensor
    gold: torch.Tensor
    target_row: torch.Tensor
    target_group: torch.Tensor


class Probe:
    def __init__(self, model, tokenizer, edited_ids):
        self.model = model
        self.edited = edited_ids
        vocab_size = model.config.vocab_size
        self.row_of = torch.full((vocab_size,), -1, dtype=torch.long)
        self.row_of[edited_ids] = torch.arange(len(edited_ids))
        special = set(tokenizer.all_special_ids)
        pieces = tokenizer.batch_decode([[i] for i in range(vocab_size)], skip_special_tokens=False)
        self.group_of = torch.tensor([group_of(p, i in special) for i, p in enumerate(pieces)])
        self.selected_groups = [torch.where(self.group_of[edited_ids] == group)[0] for group in range(len(GROUPS))]
        self.other_groups = [torch.where((self.row_of < 0) & (self.group_of == group))[0]
                             for group in range(len(GROUPS))]
        self.calls = self.input_tokens = self.scored_tokens = 0

    @torch.no_grad()
    def observe(self, prefix, answer):
        ids = torch.tensor([prefix + answer[:-1]])
        hidden = self.model.model(ids, use_cache=False).last_hidden_state[0, len(prefix) - 1:]
        logits = self.model.get_output_embeddings()(hidden).float()
        targets = torch.tensor(answer)
        self.calls += 1
        self.input_tokens += ids.numel()
        self.scored_tokens += len(answer)
        return Observation(hidden.float(), logits[:, self.edited],
                           torch.stack([logits[:, ids].logsumexp(1) for ids in self.other_groups], dim=1),
                           logits.gather(1, targets[:, None]).flatten(), self.row_of[targets],
                           self.group_of[targets])

    def read(self, observation, readout):
        delta = readout(observation.hidden) if readout is not None else torch.zeros_like(observation.selected)
        selected = observation.selected + delta
        safe = observation.target_row.clamp_min(0)
        gold = observation.gold + delta.gather(1, safe[:, None]).flatten() * (observation.target_row >= 0)
        log_z = torch.logaddexp(selected.logsumexp(1), observation.other.logsumexp(1))
        # A partition with no selected rows has no differentiable empty logsumexp.
        group_z = torch.stack([
            torch.logaddexp(selected[:, ids].logsumexp(1), observation.other[:, group])
            if ids.numel() else observation.other[:, group]
            for group, ids in enumerate(self.selected_groups)
        ], dim=1)
        parent_z = torch.logaddexp(observation.selected.logsumexp(1), observation.other.logsumexp(1))
        kl = log_z - parent_z - ((observation.selected - parent_z[:, None]).exp() * delta).sum(1)
        return log_z - gold, group_z - log_z[:, None], kl

    def counters(self):
        return {key: getattr(self, key) for key in ("calls", "input_tokens", "scored_tokens")}


def empirical_targets(rows, own):
    # Book-balanced backoff, with the focal book held out of every fitted target.
    counts = defaultdict(lambda: defaultdict(Counter))
    for row in rows:
        for cue, group in zip(row.cues, own[row.id].target_group.tolist()):
            for key in (None, cue[0], cue):
                counts[row.book][key][group] += 1

    def measure(others, key, prior=None):
        active = [torch.tensor([counts[book][key][group] for group in range(len(GROUPS))], dtype=torch.float)
                  for book in others if counts[book][key]]
        if not active:
            return prior, 0, 0
        sums = torch.tensor([float(count.sum()) for count in active])
        distribution = torch.stack([n / size for n, size in zip(active, sums)]).mean(0)
        positions = int(sums.sum())
        if prior is not None:
            effective = positions * min(1.0, len(active) / 2)
            distribution = (effective * distribution + PRIOR_POSITIONS * prior) / (effective + PRIOR_POSITIONS)
        return distribution, positions, len(active)

    tables = {}
    for book, cases in by_book(rows).items():
        others = [candidate for candidate in counts if candidate != book]
        if len(others) < 2:
            raise ValueError("Grouped estimation requires at least three training books")
        unconditional, _, _ = measure(others, None)
        pending = {}
        for cue in sorted({cue for row in cases for cue in row.cues}):
            parent, _, _ = measure(others, cue[0], unconditional)
            pending[cue] = measure(others, cue, parent)
        tables[book] = pending
    targets = {r.id: torch.stack([tables[r.book][cue][0] for cue in r.cues]) for r in rows}
    audit = {book: [{"inside_dialogue": cue[0], "previous_group": cue[1], "probability": q.tolist(),
                     "positions": size, "books": support} for cue, (q, size, support) in table.items()]
             for book, table in tables.items()}
    return targets, audit


def fit(probe, own, targets, batches, strength, args):
    torch.manual_seed(args.seed)
    readout = Readout(probe.model.config.hidden_size, len(probe.edited), args.rank, CAP)
    optimizer = torch.optim.AdamW(readout.parameters(), lr=args.lr)
    trace = []
    started = time.perf_counter()
    for step, batch in enumerate(batches, 1):
        losses = []
        for key in batch:
            observation = own[key]
            nll, log_groups, kl = probe.read(observation, readout)
            loss = nll.mean()
            if strength is not None:
                structure = observation.target_group < STRUCTURE
                group_ce = -(targets[key] * log_groups.masked_fill(~torch.isfinite(log_groups), 0)).sum(1)
                loss = (HARD_FLOOR * loss + (1 - HARD_FLOOR) * (group_ce + structure * nll).mean()
                        + strength * kl.mean())
            losses.append(loss)
        loss = torch.stack(losses).mean()
        if not torch.isfinite(loss):
            raise ValueError(f"Nonfinite training loss at step {step}")
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(readout.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step % 10 == 0 or step == len(batches):
            trace.append({"step": step, "loss": float(loss.detach())})
    return readout.eval(), {"trace": trace, "seconds": time.perf_counter() - started}


def save_readout(path, readout, edited):
    save_file(dict(readout.state_dict(), token_ids=edited), str(path),
              metadata={"cap": str(readout.cap), "formula": "delta=cap*tanh(up(down(h.float()))/cap)"})


def load_readout(path):
    """Return the CPU evaluation readout and sorted output-row indices."""
    with safe_open(str(path), framework="pt", device="cpu") as stream:
        down = stream.get_tensor("down.weight")
        up = stream.get_tensor("up.weight")
        edited = stream.get_tensor("token_ids")
        rank, hidden_size = down.shape
        operator = Readout(hidden_size, len(edited), rank, float(stream.metadata()["cap"]))
        operator.load_state_dict({"down.weight": down, "up.weight": up})
    return operator.eval().requires_grad_(False), edited


def observe_set(probe, tokenizer, rows, prompt_tokens):
    own = {row.id: probe.observe(row.prefix, row.answer) for row in rows}
    wrong = {}
    for pair in pair_rows(rows):
        # Use the same fixed task and outline tokens for both conditions. First
        # size the shell so that either intact actual ending fits untruncated.
        for row, sibling in (pair, pair[::-1]):
            before, after = row.prompt.split(row.context)
            longest = max(len(tokenizer.encode(ctx + after, add_special_tokens=False))
                          for ctx in (row.context, sibling.context))
            shell = len(encoded_prompt(tokenizer, [{"role": "user", "content": ""}]))
            room = max(0, prompt_tokens - longest - shell - 8)
            common = tokenizer.encode(before, add_special_tokens=False)
            visible_before = (before if len(common) <= room else
                              tokenizer.decode(common[-room:] if room else [], skip_special_tokens=False))
            correct = visible_before + row.context + after
            swapped = visible_before + sibling.context + after
            correct_tokens, _, clipped_a = prefix_with(tokenizer, correct, row.context, prompt_tokens)
            swapped_tokens, _, clipped_b = prefix_with(tokenizer, swapped, sibling.context, prompt_tokens)
            if clipped_a or clipped_b:
                raise ValueError("Matched condition swap would clip the common prompt")
            positive = own[row.id] if correct_tokens == row.prefix else probe.observe(correct_tokens, row.answer)
            negative = probe.observe(swapped_tokens, row.answer)
            anchors = anchor_indices(row, sibling, correct)
            wrong[(row.id, sibling.id)] = (positive, negative, anchors, len(correct_tokens), len(swapped_tokens))
    return own, wrong


def means(entries):
    vals = defaultdict(list)
    for entry in entries:
        for key, value in entry.items():
            if value is not None:
                vals[key].append(value)
    return {key: stats.mean(value) for key, value in vals.items()}


@torch.no_grad()
def score(probe, rows, observed, readout):
    own, wrong = observed
    cases = {}
    for row in rows:
        observation = own[row.id]
        nll, log_groups, kl = probe.read(observation, readout)
        structure = observation.target_group < STRUCTURE
        group_targets = F.one_hot(observation.target_group, len(GROUPS))
        group_brier = (group_targets - log_groups.exp()).square().sum(1).mean()
        cases[row.id] = {"nll": float(nll.mean()), "structure_nll": float(nll[structure].mean()) if structure.any() else None,
                         "group_brier": float(group_brier), "kl_from_parent": float(kl.mean())}
    pairs = []
    for pair in pair_rows(rows):
        samples = []
        for row, sibling in (pair, pair[::-1]):
            true, swapped, anchors, a_tokens, b_tokens = wrong[(row.id, sibling.id)]
            a, _, _ = probe.read(true, readout)
            b, _, _ = probe.read(swapped, readout)
            gap = b - a
            indices = sorted({i for record in anchors for i in record["indices"]})
            annotated = sorted({i for record in anchors if record["annotated"] for i in record["indices"]})
            samples.append({"id": row.id, "swap": sibling.id, "nll_correct": float(a.mean()),
                            "nll_wrong": float(b.mean()), "contrast": float(gap.mean()),
                            "anchor_gap": float(gap[indices].mean()) if indices else None,
                            "annotated_anchor_gap": float(gap[annotated].mean()) if annotated else None,
                            "anchors": anchors, "prompt_lengths": [a_tokens, b_tokens]})
        averaged = means([{key: entry[key] for key in ("contrast", "anchor_gap", "annotated_anchor_gap")}
                          for entry in samples])
        pairs.append({"book": pair[0].book, "samples": samples, "average": averaged,
                      "both_positive": int(all(entry["contrast"] > 0 for entry in samples))})
    books = {book: means(cases[row.id] for row in cases_in_book) for book, cases_in_book in by_book(rows).items()}
    for book, average in books.items():
        average.update(means(dict(entry["average"], both_positive=entry["both_positive"])
                             for entry in pairs if entry["book"] == book))
    return {"macro": means(books.values()), "books": books, "cases": cases, "pairs": pairs}


def grams(sequence, width):
    return list(zip(*(sequence[i:] for i in range(width))))


@torch.no_grad()
def generate(model, tokenizer, rows, readout, probe, token_budget, train_grams):
    def apply_readout(module, inputs, logits):
        return logits.float().index_add(-1, probe.edited, readout(inputs[0]))

    tokenizer.padding_side = "left"
    batch = tokenizer.pad({"input_ids": [row.prefix for row in rows]}, padding=True, return_tensors="pt")
    ends = {tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>")}
    handle = model.get_output_embeddings().register_forward_hook(apply_readout) if readout is not None else None
    try:
        result = model.generate(**batch, do_sample=False, max_new_tokens=token_budget, use_cache=True,
                                eos_token_id=sorted(ends), pad_token_id=tokenizer.pad_token_id)
    finally:
        if handle is not None:
            handle.remove()
    records = []
    for row, decoded in zip(rows, result[:, batch.input_ids.shape[1]:].tolist()):
        end = next((i for i, token in enumerate(decoded) if token in ends), len(decoded))
        ids = decoded[:end]
        prose = tokenizer.decode(ids, skip_special_tokens=False)
        repeat = grams(ids, 4)
        source_copy = grams(prose, 12)
        prompt_grams = set(grams(row.visible, 12))
        metrics = {"repeat_4gram": 1 - len(set(repeat)) / len(repeat) if repeat else 0.0,
                   "new_train_copy_12gram": sum(g in train_grams and g not in prompt_grams for g in source_copy)
                   / max(1, len(source_copy)), "han_fraction": sum(len(s) for s in HAN.findall(prose))
                   / max(1, sum(not c.isspace() for c in prose)),
                   "generated_tokens": len(ids), "end_of_turn": int(end < len(decoded)),
                   "role_token": int(any(token in tokenizer.all_special_ids for token in ids))}
        groups = Counter(probe.group_of[ids].tolist())
        real_ids = row.answer[:len(ids)]
        real_groups = Counter(probe.group_of[real_ids].tolist())
        if ids and real_ids:
            metrics["surface_group_tv"] = .5 * sum(abs(groups[i] / len(ids) - real_groups[i] / len(real_ids))
                                                   for i in range(len(GROUPS)))
        records.append({"id": row.id, "book": row.book, "chapter": row.chapter, "text": prose, "tokens": ids,
                        "group_counts": dict(zip(GROUPS, (groups[i] for i in range(len(GROUPS))))),
                        "human_probe_group_counts": dict(zip(GROUPS, (real_groups[i] for i in range(len(GROUPS))))),
                        "metrics": metrics})
    return {"macro": means(record["metrics"] for record in records), "records": records}


def decide(results):
    baseline = results["parent"]["score"]["macro"] | results["parent"]["generation"]["macro"]
    anchored_books = sum("anchor_gap" in values for values in results["parent"]["score"]["books"].values())
    diagnostics = {}
    for name, report in results.items():
        if name == "parent":
            continue
        values = report["score"]["macro"] | report["generation"]["macro"]
        differences = {key: values[key] - baseline[key] for key in baseline if key in values}
        failures = [key for key, limit in DEV_GUARDS.items() if key not in differences
                    or differences[key] * (-1 if key == "han_fraction" else 1) > limit]
        if differences["role_token"] > 0:
            failures.append("role_token")
        if values["generated_tokens"] < .75 * baseline["generated_tokens"]:
            failures.append("generation_too_short_vs_parent")
        margin = differences.get("contrast", 0)
        anchor_margin = differences.get("anchor_gap", 0)
        if margin < MIN_GAIN:
            failures.append("minimum_contrast_gain")
        if anchored_books < 2 or anchor_margin < 0:
            failures.append("anchor_noninferiority")
        diagnostics[name] = {"differences_vs_parent": differences, "failed": failures}
    # Contrast is primary. Brier only breaks numerical contrast ties on dev.
    best_failures = min(len(record["failed"]) for record in diagnostics.values())
    viable = [name for name, record in diagnostics.items() if len(record["failed"]) == best_failures]
    best_margin = max(diagnostics[name]["differences_vs_parent"].get("contrast", 0) for name in viable)
    near = [name for name in viable if best_margin - diagnostics[name]["differences_vs_parent"].get("contrast", 0) <= .01]
    challenger = min(near, key=lambda name: (diagnostics[name]["differences_vs_parent"]["group_brier"], name))
    return {"challenger": challenger, "dev_recommendation": challenger if best_failures == 0 else "parent",
            "contrast_tie_band": near, "anchor_books": anchored_books, "candidate_diagnostics": diagnostics}


def paired_deltas(profiles):
    parent = profiles["parent"]["score"]["books"]
    return {name: {book: {key: metric - parent[book][key] for key, metric in record.items() if key in parent[book]}
                   for book, record in values["score"]["books"].items()}
            for name, values in profiles.items() if name != "parent"}


def identity(args):
    return {"panel": file_digest(args.panel), "script": file_digest(Path(__file__)),
            "readout_source": file_digest(Path(__file__).with_name("creative_decision_study.py")),
            "model_paths_sha256": {file.name: file_digest(file) for file in sorted(args.model.iterdir())
                                   if file.suffix == ".safetensors" or file.name.endswith(".json")},
            "settings": {k: v for k, v in vars(args).items() if k not in {"phase", "model", "out", "panel"}},
            "versions": {"torch": torch.__version__, "transformers": transformers.__version__}}


def model_and_tokenizer(path):
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, local_files_only=True)
    return model.eval().requires_grad_(False), tokenizer


def validate(raw):
    book_splits = defaultdict(set)
    for row in raw:
        book_splits[row["book"]].add(row["split"])
    if set().union(*book_splits.values()) != {"train", "dev", "test"}:
        raise ValueError("Expected train, dev and test splits")
    if any(len(splits) != 1 for splits in book_splits.values()) or len({r["id"] for r in raw}) != len(raw):
        raise ValueError("All source books must stay in one split and row IDs must be unique")


def blind_files(out, rows, results, challenger, seed):
    selections = ["parent", challenger]
    snippets = {name: {r["id"]: r for r in results[name]["generation"]["records"]} for name in selections}
    rng = random.Random(seed)
    blind = []
    key = {}
    for row in rows:
        order = rng.sample(selections, len(selections))
        key[row.id] = dict(zip("AB", order))
        blind.append({"id": row.id, "book": row.book, "chapter": row.chapter,
                      "prompt_visible_to_model": row.visible, "previous_chapter_ending": row.context,
                      "outputs": {letter: snippets[name][row.id]["text"] for letter, name in key[row.id].items()}})
    dump(out / "blind.json", blind)
    dump(out / "blind_key.json", key)


def run(args):
    started = time.perf_counter()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    target = args.out / f"{args.phase}.json"
    if target.exists():
        raise FileExistsError(f"Use a fresh output directory for an independent rerun: {target}")
    audit = identity(args)
    freeze_path = args.out / "freeze.json"
    frozen = None
    if args.phase == "test":
        frozen = load(freeze_path)
        if audit != frozen["identity"] or frozen["dev_sha256"] != file_digest(args.out / "dev.json"):
            raise ValueError("Input, code, checkpoint, budget or development run changed after freezing")
    raw = load(args.panel)["rows"]
    validate(raw)
    model, tokenizer = model_and_tokenizer(args.model)
    training = make_rows(tokenizer, [item for item in raw if item["split"] == "train"], args)
    rows = make_rows(tokenizer, [item for item in raw if item["split"] == args.phase], args)
    generation_rows = [values[0] for values in by_book(rows).values()]
    train_grams = {gram for row in training for gram in grams(row.target, 12)}
    train_vocab = torch.tensor(sorted({i for row in training for i in row.answer}), dtype=torch.long)
    probe = Probe(model, tokenizer, train_vocab)
    profiles = {"parent": None}
    report = {"identity": audit, "phase": args.phase, "group_names": GROUPS, "profiles": {},
              "edited_rows": len(train_vocab), "training_rows": [row.id for row in training],
              "rows": [{"id": r.id, "book": r.book, "chapter": r.chapter, "prompt_tokens": len(r.prefix),
                        "clipped_prompt": r.clipped_prompt, "scored_tokens": len(r.answer)} for r in rows]}
    if args.phase == "dev":
        own = {row.id: probe.observe(row.prefix, row.answer) for row in training}
        targets, report["group_targets_by_excluded_book"] = empirical_targets(training, own)
        rng = random.Random(args.seed)
        batches = [rng.sample(list(own), min(args.batch_size, len(own))) for _ in range(args.steps)]
        report["batch_ids"] = batches
        report["training_cost"] = probe.counters()
        for name, strength in ARMS.items():
            profiles[name], report["profiles"][name] = fit(probe, own, targets, batches, strength, args)
            save_readout(args.out / f"{name}.safetensors", profiles[name], train_vocab)
            print("fit", name, flush=True)
    else:
        for name, digest in frozen["adapter_sha256"].items():
            path = args.out / f"{name}.safetensors"
            if file_digest(path) != digest:
                raise ValueError(f"Adapter changed after freezing: {name}")
            profiles[name], edited = load_readout(path)
            if not torch.equal(edited, train_vocab):
                raise ValueError(f"Mismatched token rows: {name}")
    before = probe.counters()
    observed = observe_set(probe, tokenizer, rows, args.prompt_tokens)
    report["scoring_cost"] = {k: v - before[k] for k, v in probe.counters().items()}
    print("observed", args.phase, report["scoring_cost"], flush=True)
    for name, readout in profiles.items():
        profile = report["profiles"].setdefault(name, {})
        profile["score"] = score(probe, rows, observed, readout)
        if not frozen or name in ("parent", frozen["decision"]["challenger"]):
            budget = args.dev_generate_tokens if not frozen else args.test_generate_tokens
            generation_started = time.perf_counter()
            profile["generation"] = generate(model, tokenizer, generation_rows, readout, probe, budget, train_grams)
            profile["generate_seconds"] = time.perf_counter() - generation_started
        print(args.phase, name, profile["score"]["macro"], flush=True)
    report["paired_book_differences_vs_parent"] = paired_deltas(report["profiles"])
    report["elapsed_seconds"] = time.perf_counter() - started
    if args.phase == "dev":
        report["decision"] = decide(report["profiles"])
        dump(target, report)
        dump(freeze_path, {"identity": audit, "dev_sha256": file_digest(target), "decision": report["decision"],
                           "adapter_sha256": {name: file_digest(args.out / f"{name}.safetensors") for name in ARMS}})
    else:
        report["frozen_decision"] = frozen["decision"]
        report["freeze_sha256"] = file_digest(freeze_path)
        challenger = frozen["decision"]["challenger"]
        test_diagnostic = decide({name: report["profiles"][name] for name in ("parent", challenger)})
        report["challenger_test_diagnostic"] = test_diagnostic["candidate_diagnostics"][challenger]
        report["passed_both_numeric_screens"] = (frozen["decision"]["dev_recommendation"] == challenger
                                                 and not report["challenger_test_diagnostic"]["failed"])
        blind_files(args.out, generation_rows, report["profiles"], challenger, args.seed)
        dump(target, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("dev", "test"))
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--steps", type=int, default=48)
    parser.add_argument("--lr", type=float, default=.0025)
    parser.add_argument("--batch-size", type=int, default=3)
    parser.add_argument("--prompt-tokens", type=int, default=640)
    parser.add_argument("--answer-tokens", type=int, default=96)
    parser.add_argument("--dev-generate-tokens", type=int, default=64)
    parser.add_argument("--test-generate-tokens", type=int, default=144)
    run(parser.parse_args())
