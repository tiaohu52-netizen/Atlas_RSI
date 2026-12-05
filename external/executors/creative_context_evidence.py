"""Measure how earlier chapters change the probabilities of actual later prose.

The short prefix and the full prefix end with the same current passage. The
model sees neither chapter titles nor a summary of the chapters used as targets.
Invoke with python -m external.executors.creative_context_evidence --help.
"""
import argparse
import bisect
import hashlib
import json
import statistics
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from atlas_runtime.loop_reference import reference_logits


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def text_hash(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def write_report(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                   encoding="utf-8")
    tmp.replace(path)


def tilt(full_logp, short_logp, strength):
    if strength == 0:
        return full_logp
    support = ((full_logp - short_logp) * .5).tanh()
    return (full_logp + strength * support).log_softmax(-1)


class Book:
    def __init__(self, chapters, originals, name):
        self.directory = chapters / name
        manifest = json.loads((self.directory / "manifest.json").read_text(encoding="utf-8-sig"))
        self.chapters = {row["index"]: row for row in manifest["chapters"]}
        self.original_path = originals / manifest["source_file"]
        raw = self.original_path.read_bytes()
        self.sha256 = hashlib.sha256(raw).hexdigest()
        try:
            self.original = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            self.original = raw.decode("gb18030")
        self.line_ends = [i for i, char in enumerate(self.original) if char == "\n"]
        self.cache = {}

    def passage(self, chapter, fraction):
        key = (chapter, fraction)
        if key in self.cache:
            return self.cache[key]
        row = self.chapters[chapter]
        path = self.directory / row["file"]
        lines = path.read_text(encoding="utf-8-sig").splitlines()
        center = fraction * (len(lines) - 1)
        for index in sorted(range(len(lines)), key=lambda i: abs(i - center)):
            excerpt = lines[index].strip()
            if len(excerpt) < 32 or excerpt.lower().startswith(("ps", "p.s", "作者的话")):
                continue
            start = self.original.find(excerpt)
            if start == -1 or self.original.find(excerpt, start + 1) != -1:
                continue
            ref = {"chapter": chapter, "chapter_title": row["title"], "split_file": str(path),
                   "split_line": index + 1, "original_line": bisect.bisect_left(self.line_ends, start) + 1,
                   "original_char_offset": start, "characters": len(excerpt), "sha256": text_hash(excerpt)}
            self.cache[key] = (excerpt, ref)
            return self.cache[key]
        raise ValueError(f"No uniquely verifiable paragraph in {path}")


@torch.inference_mode()
def score_excerpt(model, full, short, target, strengths):
    labels = torch.tensor(target)[:, None]
    a = reference_logits(model, "cpu", full, target, True).float().log_softmax(-1)
    b = reference_logits(model, "cpu", short, target, True).float().log_softmax(-1)
    scores = {"recent": -b.gather(1, labels).mean().item()}
    for strength in strengths:
        q = tilt(a, b, strength)
        scores[format(strength, "g")] = -q.gather(1, labels).mean().item()
    return scores


def measure_book(book, model, tokenizer, protocol, strengths):
    sep = tokenizer.encode("\n\n", add_special_tokens=False)
    def ids(text, limit):
        return tokenizer.encode(text, add_special_tokens=False)[:limit]

    pairs = []
    for fraction in protocol["fractions"]:
        first = round(len(book.chapters) * fraction)
        centers = [first, first + protocol["stage_separation"]]
        stages, histories, targets = [], [], []
        for center in centers:
            past = [book.passage(center + offset, protocol["history_paragraph_quantile"])
                    for offset in protocol["history_offsets"]]
            future = [book.passage(center + offset, protocol["future_paragraph_quantile"])
                      for offset in protocol["future_offsets"]]
            offsets = [r["original_char_offset"] for _, r in past + future]
            if offsets != sorted(set(offsets)):
                raise ValueError(f"Source chronology differs from manifest at chapter {center}")
            recent = ids(past[-1][0], protocol["history_tokens_per_chapter"]) + sep
            full = []
            for text, _ in past:
                full.extend(ids(text, protocol["history_tokens_per_chapter"]) + sep)
            histories.append((full, recent))
            targets.append([ids(text, protocol["future_tokens_per_chapter"]) for text, _ in future])
            stages.append({"cutoff": center, "history": [r for _, r in past],
                           "future": [r for _, r in future], "full_tokens": len(full),
                           "recent_tokens": len(recent)})
        scores = []
        for side, (full, recent) in enumerate(histories):
            for candidate, spans in enumerate(targets):
                for j, target in enumerate(spans):
                    scores.append({"side": side, "candidate": candidate, "future_index": j,
                                   "tokens": len(target),
                                   "nll": score_excerpt(model, full, recent, target, strengths)})
        pairs.append({"stages": stages, "scores": scores})
    return {"original": str(book.original_path), "original_sha256": book.sha256, "pairs": pairs}


def summarize(books, keys):
    metrics = {}
    for key in keys:
        by_book = {}
        for name, result in books.items():
            margins, matched = [], []
            for pair in result["pairs"]:
                paired_margins = []
                for side in (0, 1):
                    losses = [statistics.mean(row["nll"][key] for row in pair["scores"]
                                              if row["side"] == side and row["candidate"] == candidate)
                              for candidate in (0, 1)]
                    matched.append(losses[side])
                    paired_margins.append(losses[1 - side] - losses[side])
                margins.append(paired_margins)
            by_book[name] = {
                "matched_nll": statistics.mean(matched), "margins_nats": margins,
                "pair_rate": statistics.mean(min(m) > 0 for m in margins),
                "side_rate": statistics.mean(v > 0 for m in margins for v in m)}
        metrics[key] = {m: statistics.mean(x[m] for x in by_book.values())
                        for m in ("pair_rate", "side_rate", "matched_nll")}
        metrics[key]["by_book"] = by_book
    return metrics


def choose_strength(scores):
    root = scores["0"]
    eligible = [k for k, v in scores.items() if k != "recent"
                and v["pair_rate"] >= root["pair_rate"] and v["matched_nll"] <= root["matched_nll"]]
    return min(eligible, key=lambda k: (-scores[k]["pair_rate"], scores[k]["matched_nll"], float(k)))


def run(args):
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    identity = {"protocol_sha256": file_hash(args.protocol), "model_path": str(args.model.resolve()),
                "weight_sha256": file_hash(args.model / "model.safetensors"),
                "tokenizer_sha256": file_hash(args.model / "tokenizer.json"),
                "tokenizer_config_sha256": file_hash(args.model / "tokenizer_config.json"),
                "model_config_sha256": file_hash(args.model / "config.json"),
                "implementation_sha256": file_hash(Path(__file__)),
                "torch": torch.__version__, "dtype": "bfloat16"}
    freeze_file = args.out / "selection.json"
    if args.phase == "test":
        frozen = json.loads(freeze_file.read_text(encoding="utf-8"))
        if frozen["identity"] != identity or file_hash(args.out / "dev.json") != frozen["dev_sha256"]:
            raise ValueError("Test requires the same model, operator, protocol and frozen development result")
        selected = frozen["selected_strength"]
        strengths = sorted({0.0, float(selected)})
    else:
        selected = None
        strengths = protocol["strengths"]
    torch.set_num_threads(args.threads)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16,
                                                local_files_only=True).eval()
    books = {}
    for name in protocol[args.phase + "_books"]:
        book = Book(args.chapters, args.originals, name)
        books[name] = measure_book(book, model, tokenizer, protocol, strengths)
        print(args.phase, name, len(books[name]["pairs"]), flush=True)
    metrics = summarize(books, ["recent", *(format(v, "g") for v in strengths)])
    path = args.out / (args.phase + ".json")
    write_report(path, {"identity": identity, "phase": args.phase, "frozen_strength": selected,
                        "protocol": protocol, "metrics": metrics, "books": books})
    if args.phase == "dev":
        selected = choose_strength(metrics)
        write_report(freeze_file, {"identity": identity, "dev_sha256": file_hash(path),
                                   "selected_strength": selected})
    print("frozen strength", selected,
          {k: (v["pair_rate"], round(v["matched_nll"], 5)) for k, v in metrics.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--chapters", type=Path, required=True)
    parser.add_argument("--originals", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--phase", choices=("dev", "test"), required=True)
    parser.add_argument("--threads", type=int, default=2)
    run(parser.parse_args())
