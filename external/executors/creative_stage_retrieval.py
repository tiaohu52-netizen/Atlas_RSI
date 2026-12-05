"""Compare lexical and local BGE scoring on verified same-book passage pairs."""

import argparse
import itertools
import json
import math
import random
import re
import statistics as stats
import time
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
import transformers
from transformers import AutoModel, AutoTokenizer

from .creative_context_evidence import Book, file_hash, text_hash, write_report


HAN = re.compile(r"[\u3400-\u9fff]+")
CHOICES = ("character_bigram", "bge_cls", "equal_mix", "bigram_minus_background", "bge_minus_background")


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def windows(text, n):
    for run in HAN.finditer(text):
        for i in range(run.start(), run.end() - n + 1):
            yield i, text[i:i + n]


def mask_common(text, shared):
    covered = {j for i, key in windows(text, 3) if key in shared for j in range(i, i + 3)}
    masked = "".join(c if i not in covered else "[MASK]" if i - 1 not in covered else ""
                     for i, c in enumerate(text))
    return masked, len(covered)


def bigram_cosine(left, right):
    denominator = math.sqrt(sum(n * n for n in left.values()) * sum(n * n for n in right.values()))
    return sum(n * right[key] for key, n in left.items()) / denominator if denominator else 0.0


class SentenceEncoder:
    def __init__(self, model_path):
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        self.model = AutoModel.from_pretrained(model_path, use_safetensors=True, local_files_only=True).eval()
        self.cache = {}
        self.forward_calls = self.texts_encoded = 0

    @torch.inference_mode()
    def __call__(self, texts):
        missing = list(dict.fromkeys(text for text in texts if text not in self.cache))
        for start in range(0, len(missing), 24):
            batch = missing[start:start + 24]
            tokens = self.tokenizer(batch, padding=True, return_tensors="pt", truncation=False)
            if tokens.input_ids.shape[1] > self.model.config.max_position_embeddings:
                raise ValueError("BGE cannot encode a full comparison window")
            outputs = self.model(**tokens).last_hidden_state[:, 0, :].float()
            self.cache.update(zip(batch, F.normalize(outputs, p=2, dim=1).tolist()))
            self.forward_calls += 1
            self.texts_encoded += len(batch)
        return {text: torch.tensor(self.cache[text]) for text in set(texts)}


def score_candidates(histories, futures, background, encode, scales=None):
    """Return 2x2 similarities; rows condition on past bouts and columns on real future bouts."""
    past_texts = list(itertools.chain.from_iterable(histories))
    future_texts = list(itertools.chain.from_iterable(futures))
    texts = past_texts + future_texts + [background]
    shared = {key for text in past_texts for _, key in windows(text, 3)} & {
        key for text in future_texts for _, key in windows(text, 3)}
    masked = {text: mask_common(text, shared) for text in texts}
    embeddings = encode(texts + [item[0] for item in masked.values()])
    counts = {text: Counter(key for _, key in windows(text, 2)) for text in texts}

    def lexical(a, b):
        return bigram_cosine(counts[a], counts[b])

    def bge(a, b):
        return float(embeddings[a] @ embeddings[b])

    def masked_bge(a, b):
        return bge(masked[a][0], masked[b][0])

    def matrix(fn):
        return [[stats.mean(fn(a, b) for a in context for b in target) for target in futures]
                for context in histories]

    def centered(scores, fn):
        neutral = [stats.mean(fn(background, text) for text in candidate) for candidate in futures]
        return [[score - bias for score, bias in zip(row, neutral)] for row in scores], neutral

    lex = matrix(lexical)
    sem = matrix(bge)
    lex_centered, lex_background = centered(lex, lexical)
    sem_centered, sem_background = centered(sem, bge)
    results = {"character_bigram": lex, "bge_cls": sem, "bigram_minus_background": lex_centered,
               "bge_minus_background": sem_centered, "bge_shared_trigrams_masked": matrix(masked_bge)}
    diagnostic = {"shared_han_trigram_types": len(shared),
                  "past_characters_masked": [masked[text][1] for text in past_texts],
                  "future_characters_masked": [masked[text][1] for text in future_texts],
                  "background_candidate_scores": {"character_bigram": lex_background, "bge_cls": sem_background}}
    if scales is not None:
        add_mixture(results, scales)
    return results, diagnostic


def add_mixture(scores, scales):
    lex, sem = scores["character_bigram"], scores["bge_cls"]
    scores["equal_mix"] = [[.5 * x / scales["character_bigram"] + .5 * y / scales["bge_cls"]
                            for x, y in zip(left, right)] for left, right in zip(lex, sem)]


def visible_passage(book, chapter, quantile, tokenizer, token_limit):
    paragraph, reference = book.passage(chapter, quantile)
    if paragraph.strip() == reference["chapter_title"].strip():
        raise ValueError(f"Chapter title would enter the comparison at {chapter}")
    tokens = tokenizer(paragraph, add_special_tokens=False, return_offsets_mapping=True)
    end = len(paragraph)
    if len(tokens["offset_mapping"]) > token_limit:
        end = min(tokens["offset_mapping"][token_limit - 1][1], tokens["offset_mapping"][token_limit][0])
    visible = paragraph[:end]
    if not visible.strip():
        raise ValueError(f"Empty visible source after token clipping in chapter {chapter}")
    return visible, dict(reference, visible_characters=end, visible_sha256=text_hash(visible),
                         nominal_qwen_tokens=min(token_limit, len(tokens["input_ids"])))


def measure(book, protocol, tokenizer, encoder, expected_dev=None):
    def clip(chapter, kind):
        return visible_passage(book, chapter, protocol[kind + "_paragraph_quantile"], tokenizer,
                               protocol[kind + "_tokens_per_chapter"])

    early, early_ref = visible_passage(book, 2, .5, tokenizer, protocol["history_tokens_per_chapter"])
    pairs = []
    for fraction in protocol["fractions"]:
        first = round(len(book.chapters) * fraction)
        past, future, stages = [], [], []
        for cutoff in (first, first + protocol["stage_separation"]):
            p = [clip(cutoff + offset, "history") for offset in protocol["history_offsets"]]
            f = [clip(cutoff + offset, "future") for offset in protocol["future_offsets"]]
            locations = [ref["original_char_offset"] for _, ref in p + f]
            if locations != sorted(set(locations)):
                raise ValueError(f"Manifest chronology differs from original at chapter {cutoff}")
            past.append([text for text, _ in p])
            future.append([text for text, _ in f])
            stages.append({"cutoff": cutoff, "history": [ref for _, ref in p], "future": [ref for _, ref in f]})
        if expected_dev is not None:
            expected = expected_dev["pairs"][len(pairs)]["stages"]
            for new, old in zip(stages, expected):
                if new["cutoff"] != old["cutoff"] or any(
                    [r["sha256"] for r in new[kind]] != [r["sha256"] for r in old[kind]]
                    for kind in ("history", "future")
                ):
                    raise ValueError("Development passages differ from the previous Qwen study")
        results, diagnostic = score_candidates(past, future, early, encoder)
        pairs.append({"stages": stages, "scores": results, "diagnostics": diagnostic})
    return {"original": str(book.original_path), "original_sha256": book.sha256, "background": early_ref, "pairs": pairs}


def margins(scores):
    return [scores[0][0] - scores[0][1], scores[1][1] - scores[1][0]]


def summary(books):
    result = {}
    sample = next(iter(books.values()))["pairs"][0]["scores"]
    for method in sample:
        by_book = {}
        for book, data in books.items():
            differences = [margins(pair["scores"][method]) for pair in data["pairs"]]
            by_book[book] = {"margins": differences,
                             "strict_pairs": sum(min(pair) > 1e-7 for pair in differences),
                             "sides": sum(x > 1e-7 for pair in differences for x in pair),
                             "ties": sum(abs(x) <= 1e-7 for pair in differences for x in pair)}
        result[method] = {"strict_pairs": sum(x["strict_pairs"] for x in by_book.values()),
                          "sides": sum(x["sides"] for x in by_book.values()),
                          "ties": sum(x["ties"] for x in by_book.values()), "by_book": by_book}
    return result


def uncertainty(results, challenger, baseline, metric, per_book_n):
    values = [(book[metric] - results[baseline]["by_book"][key][metric]) / per_book_n
              for key, book in results[challenger]["by_book"].items()]
    rng = random.Random(177)
    draws = sorted(stats.mean(rng.choices(values, k=len(values))) for _ in range(10000))
    observed = abs(stats.mean(values))
    flips = list(itertools.product((-1, 1), repeat=len(values)))
    return {"book_mean_change": stats.mean(values), "bootstrap_interval_95": [draws[250], draws[9749]],
            "exact_sign_flip_p_two_sided": sum(abs(stats.mean(s * v for s, v in zip(sign, values)))
                                                >= observed - 1e-12 for sign in flips) / len(flips),
            "book_differences": values, "winner_books": sum(x > 0 for x in values),
            "tied_books": sum(x == 0 for x in values), "loser_books": sum(x < 0 for x in values)}


def corpus_identity(chapters, originals, names, confirmed=None):
    sources = {}
    for name in names:
        manifest = chapters / name / "manifest.json"
        info = load(manifest)
        manifest_original = originals / info.get("source_file", "")
        recorded = (confirmed or {}).get(name)
        original = Path(recorded["path"]) if recorded else manifest_original
        original_digest = file_hash(original)
        if recorded and original_digest != recorded["file_sha256"]:
            raise ValueError(f"Original changed since panel verification: {name}")
        sources[name] = {"manifest_title": info.get("book", name), "manifest_sha256": file_hash(manifest),
                         "original_name": original.name, "original_sha256": original_digest,
                         "manifest_original_name": manifest_original.name if manifest_original.is_file() else None,
                         "manifest_original_sha256": file_hash(manifest_original) if manifest_original.is_file() else None}
    return sources


def run(args):
    start = time.perf_counter()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    output = args.out / (args.phase + ".json")
    if output.exists():
        raise FileExistsError(output)
    freeze = args.out / "freeze.json"
    study = args.out.parent
    sampling_path = study / "context/protocol.json"
    rank_path = study / "context/rank_protocol.json"
    old_dev_path = study / "context/dev.json"
    base_panel = study / "panel.json"
    guard_panel = study / "repetition_holdout.json"
    protocol = load(args.protocol)
    sampling = load(sampling_path)
    excluded_names = set(sampling["dev_books"] + sampling["test_books"] + load(rank_path)["new_confirmation_books"])
    confirmed = {row["book"]: row["source"]["target"] for path in (base_panel, guard_panel)
                 for row in load(path)["rows"]}
    excluded_names.update(confirmed)
    new_names = protocol["new_books"]
    if len(new_names) != len(set(new_names)) or len(new_names) < 4 or set(new_names) & excluded_names:
        raise ValueError("Confirmation must use at least four fresh and distinct book names")
    reserved = corpus_identity(args.chapters, args.originals, sorted(excluded_names), confirmed)
    fresh = corpus_identity(args.chapters, args.originals, new_names)
    for key in ("manifest_title", "original_name", "original_sha256"):
        values = {attrs[key] for attrs in fresh.values()}
        prior = {attrs[key] for attrs in reserved.values()}
        if key.startswith("original_"):
            prior.update(attrs["manifest_" + key] for attrs in reserved.values())
        if len(values) != len(fresh) or values & prior:
            raise ValueError(f"Confirmation title or source overlaps earlier material: {key}")
    identity = {"script": file_hash(Path(__file__)), "book_source": file_hash(Path(__file__).with_name("creative_context_evidence.py")),
                "inputs": {name: file_hash(path) for name, path in {"sampling": sampling_path, "prior_rank": rank_path,
                          "prior_dev": old_dev_path, "panel": base_panel, "repetition_panel": guard_panel,
                          "protocol": args.protocol}.items()},
                "bge": {key: file_hash(args.model / key) for key in ("config.json", "tokenizer.json", "model.safetensors")},
                "qwen_tokenizer": {key: file_hash(args.crop_tokenizer / key) for key in ("tokenizer.json", "tokenizer_config.json")},
                "threads": args.threads, "torch": torch.__version__, "transformers": transformers.__version__,
                "manifests": {"prior": reserved, "fresh": fresh}}
    if args.phase == "test":
        frozen = load(freeze)
        if frozen["identity"] != identity or frozen["dev_sha256"] != file_hash(args.out / "dev.json"):
            raise ValueError("Confirmation requires the frozen development method and source identity")
    else:
        frozen = None
    encoder = SentenceEncoder(args.model)
    tokenizer = AutoTokenizer.from_pretrained(args.crop_tokenizer, local_files_only=True)
    old_dev = load(old_dev_path)["books"] if args.phase == "dev" else None
    names = sampling["dev_books"] if old_dev else new_names
    books = {}
    for name in names:
        books[name] = measure(Book(args.chapters, args.originals, name), sampling, tokenizer, encoder,
                              old_dev[name] if old_dev else None)
        print(args.phase, name, flush=True)
    if frozen:
        scales, choice = frozen["scales"], frozen["method"]
    else:
        scales = {method: max(1e-7, stats.mean(abs(diff) for evidence in books.values() for pair in evidence["pairs"]
                                              for diff in margins(pair["scores"][method])))
                  for method in ("character_bigram", "bge_cls")}
    for evidence in books.values():
        for pair in evidence["pairs"]:
            add_mixture(pair["scores"], scales)
    results = summary(books)
    if not frozen:
        choice = max(CHOICES, key=lambda name: (results[name]["strict_pairs"], results[name]["sides"], -CHOICES.index(name)))
    count = len(sampling["fractions"])
    contrasts = [(name, baseline) for name, baseline in (("bge_cls", "character_bigram"),
                    (choice, "character_bigram"), ("bge_minus_background", "bge_cls"),
                    ("bge_shared_trigrams_masked", "bge_cls")) if name != baseline]
    intervals = {f"{name}_vs_{base}": {metric: uncertainty(results, name, base, metric, denominator)
                                         for metric, denominator in (("strict_pairs", count), ("sides", 2 * count))}
                 for name, base in contrasts}
    write_report(output, {"identity": identity, "phase": args.phase, "selected_method": choice, "mix_scales": scales,
                          "pair_count": len(books) * count, "results": results, "intervals": intervals, "books": books,
                          "encoder_cost": {"batches": encoder.forward_calls, "passages": encoder.texts_encoded,
                                           "elapsed_seconds": time.perf_counter() - start}})
    if not frozen:
        write_report(freeze, {"identity": identity, "method": choice, "scales": scales, "dev_sha256": file_hash(output)})
    print(choice, {name: (metric["strict_pairs"], metric["sides"]) for name, metric in results.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("dev", "test"))
    for option in ("protocol", "model", "crop-tokenizer", "out", "chapters", "originals"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    run(parser.parse_args())
