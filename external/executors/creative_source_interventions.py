"""Measure source-visibility interventions on fixed author-written continuations."""

import argparse
from collections import defaultdict
from difflib import SequenceMatcher
from functools import lru_cache
from hashlib import file_digest
import inspect
import json
import math
from pathlib import Path
import platform
import re
import time
import unicodedata

from .creative_source_panel import DATASET, MANIFEST, RECEIPT, TASK, compact, decode_file, digest, panel_row


ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / "work/creative-operator-balance-20261123"
WORK = ROOT / "work/creative-operator-identification-20261123/parent"
MODEL = ROOT / "work/models/Qwen2.5-0.5B/060db6499f32faf8b98477b0a26969ef7d8b9987"
MAIN_PANEL_SHA256 = "643e69c767a551ad8ba879030b97f19cef57af79ea41079442b267bae865be5a"
REPETITION_SHA256 = "a66162153f41129c3b68672250a9318225672db351b94562cb40f9b60fa48803"
CHECKPOINT_SHA256 = "88c142557820ccad55bb59756bfcfcf891de9cc6202816bd346445188a0ed342"
CONDITIONS = ("00", "10", "01", "11")
TARGET_TOKENS = 32
FRESH_BOOKS = 5
FRESH_SEED = "creative-source-interventions-20261123"
FRESH_WINDOWS = ((2, 5), (6, 10), (11, 16))
KNOWN_EDITION_EXCLUSIONS = {"都重生了，又当留学生"}


def path_hash(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def load(path, expected=None):
    data = path.read_bytes()
    if expected is not None and digest(data) != expected:
        raise ValueError(f"source file fingerprint differs: {path}")
    return json.loads(data)


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def frozen_panels():
    return (load(OLD / "panel.json", MAIN_PANEL_SHA256),
            load(OLD / "repetition_holdout.json", REPETITION_SHA256))


def title_key(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text) if c.isalnum())


def original_editions(book, paths):
    key = title_key(book)
    return (path for path in paths if key in title_key(path.stem))


def historical_sources(main, repetition):
    editor = load(OLD / "editor/protocol.json")
    retrieval = load(OLD / "retrieval/protocol.json")
    rows = main["rows"] + repetition["rows"]
    cross_chapter = repetition["provenance"]["cross_chapter_books_excluded"]
    titles = ({row["book"] for row in rows} | set(cross_chapter) | set(retrieval["new_books"])
              | KNOWN_EDITION_EXCLUSIONS
              | {case["book"] for case in editor["cases"]})
    file_hashes = {row["source"]["target"]["file_sha256"] for row in rows}
    file_hashes.update(case["file_sha256"] for case in editor["cases"])
    file_hashes.add(editor["discussion_excerpt"]["file_sha256"])
    return titles, file_hashes


def select_new_book(book, items, paths, excluded_hashes, sft_root):
    failures = []
    for path in original_editions(book, paths):
        full, encoding, fingerprint = decode_file(path, ("utf-8-sig", "gb18030"))
        if fingerprint in excluded_hashes:
            failures.append({"path": str(path), "reason": "previously used source bytes"})
            continue
        source = (full, compact(full), encoding, fingerprint)
        selected = []
        for start, end in FRESH_WINDOWS:
            for line, record in items:
                chapter = record["chapter_index"]
                if not start <= chapter <= end:
                    continue
                try:
                    row = panel_row(record, line, chapter, "fresh", book, path, source, sft_root)
                    row_texts(row, full)
                except (ValueError, FileNotFoundError) as exc:
                    failures.append({"sft_line_1based": line, "path": str(path), "reason": str(exc)})
                    continue
                selected.append(row)
                break
            else:
                break
        if len(selected) == len(FRESH_WINDOWS):
            return selected, failures
    if not failures:
        failures.append({"reason": "original edition with matching normalized filename unavailable"})
    return [], failures


def build_fresh(sft_root, books_root):
    main, repetition = frozen_panels()
    titles, excluded_hashes = historical_sources(main, repetition)
    prior_hashes = sorted(excluded_hashes)
    manifest = load(sft_root / MANIFEST)
    dataset = sft_root / DATASET
    lines = dataset.read_bytes()
    if digest(lines) != manifest["sha256"] or manifest["sha256"] != main["provenance"]["sft_sha256"]:
        raise ValueError("SFT bytes disagree with historical manifests")
    records = defaultdict(list)
    excluded_keys = {title_key(title) for title in titles}
    for number, line in enumerate(lines.decode("utf-8-sig").split("\n"), start=1):
        if line.strip():
            record = json.loads(line)
            book = record["book"]
            chapter = record["chapter_index"]
            if title_key(book) not in excluded_keys and record["version"] == "v2_full" and 2 <= chapter <= 16:
                records[book].append((number, record))
    paths = sorted(books_root.glob("*.txt"))
    selected, exclusions = [], {}
    for book in sorted(records, key=lambda name: digest(f"{FRESH_SEED}:{name}")):
        items = sorted(records[book], key=lambda item: (item[1]["chapter_index"], item[0]))
        rows, failures = select_new_book(book, items, paths, excluded_hashes, sft_root)
        if failures:
            exclusions[book] = failures
        if rows:
            selected.extend(rows)
            excluded_hashes.add(rows[0]["source"]["target"]["file_sha256"])
        if len(selected) == FRESH_BOOKS * len(FRESH_WINDOWS):
            break
    if len(selected) != FRESH_BOOKS * len(FRESH_WINDOWS):
        raise ValueError(f"Only {len(selected) // len(FRESH_WINDOWS)} books meet the frozen source rules")
    return {
        "schema_version": 1,
        "scope": "Unscored source panel, disjoint by title and edition from listed prior experiments",
        "selection": {"seed": FRESH_SEED, "books": FRESH_BOOKS, "chapter_windows": FRESH_WINDOWS},
        "sft_sha256": manifest["sha256"],
        "historical_run_receipt_sha256": path_hash(sft_root / RECEIPT),
        "prior_excluded_titles": sorted(titles),
        "prior_excluded_edition_sha256": prior_hashes,
        "prior_panels_sha256": {str(path.relative_to(OLD)): path_hash(path) for path in (
            OLD / "panel.json", OLD / "repetition_holdout.json", OLD / "editor/protocol.json", OLD / "retrieval/protocol.json"
        )},
        "exclusions": exclusions,
        "rows": selected,
    }


@lru_cache(maxsize=1)
def verified_edition(path, encoding, file_sha256):
    full, _, found = decode_file(Path(path), (encoding,))
    if found != file_sha256:
        raise ValueError(f"original edition bytes changed: {path}")
    return full


def extract(full, ref):
    text = full[ref["char_start"]:ref["char_end_exclusive"]]
    if digest(text) != ref["text_sha256"]:
        raise ValueError(f"original passage fingerprint changed: {ref['path']}")
    return text


def row_texts(row, full=None):
    source = row["source"]
    ref = source["target"]
    if full is None:
        full = verified_edition(ref["path"], ref["encoding"], ref["file_sha256"])
    history = extract(full, source["context"])
    target = extract(full, ref)
    outline = source["outline"]
    if target != row["target"] or not compact(row["context"]).startswith(compact(history)):
        raise ValueError(f"source excerpts differ from panel: {row['id']}")
    if digest(row["prompt"]) != source["prompt_sha256"] or f"【章纲开端】\n{outline}\n\n" not in row["prompt"]:
        raise ValueError(f"outlined opening differs from verified SFT panel: {row['id']}")
    matched = compact(target)
    visible = compact(history + "\n\n" + outline)
    if any(matched[i:i + 20] in visible for i in range(len(matched) - 19)):
        raise ValueError(f"author target shares a 20-character window with exposed text: {row['id']}")
    return history, outline, target


def render(history, outline, condition):
    if condition not in CONDITIONS:
        raise ValueError(f"unknown visibility condition: {condition}")
    h, p = condition
    return (f"{TASK}\n\n【上一章结尾】\n{history if h == '1' else ''}\n\n"
            f"【章纲开端】\n{outline if p == '1' else ''}\n\n【续写正文】\n")


def matched_positions(target, source, width):
    ngrams = {tuple(source[i:i + width]) for i in range(len(source) - width + 1)}
    return sorted({position for start in range(len(target) - width + 1)
                   if tuple(target[start:start + width]) in ngrams
                   for position in range(start, start + width)})


def coverage(reference, target, source_ids, text):
    source_set = set(source_ids)
    return {
        "target_token_positions_present": [i for i, token in enumerate(reference) if token in source_set],
        "target_token_positions_in_exact_4gram": matched_positions(reference, source_ids, 4),
        "longest_compact_character_match": SequenceMatcher(None, compact(target), compact(text),
                                                           autojunk=False).find_longest_match().size,
        "tokens": len(source_ids),
        "characters": len(text),
    }


def mean(values):
    return math.fsum(values) / len(values) if values else None


def prepare(tokenizer, row, conditions_to_measure):
    history, outline, target = row_texts(row)

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    reference = encode(target)[:TARGET_TOKENS]
    if len(reference) != TARGET_TOKENS:
        raise ValueError(f"fixed target trajectory too short: {row['id']}")
    target_prefix = tokenizer.decode(reference, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    copy = {key: coverage(reference, target_prefix, encode(text), text)
            for key, text in (("H", history), ("P", outline), ("common", render("", "", "00")))}
    comparisons = {}
    available = set()
    for condition in CONDITIONS:
        text = render(history, outline, condition)
        ids = encode(text)
        available.update(ids)
        comparisons[condition] = {
            "input_text": text,
            "input_sha256": digest(text),
            "input_token_ids": ids,
            "input_tokens": len(ids),
            "visible_history_sha256": digest(history) if condition[0] == "1" else None,
            "visible_outline_sha256": digest(outline) if condition[1] == "1" else None,
            "separate_encoding_matches_join_at_target_start": ids + reference[:8] ==
                encode(text + tokenizer.decode(reference[:8], clean_up_tokenization_spaces=False)),
        }
    copy["positions_absent_from_sources_and_common"] = [i for i, token in enumerate(reference) if token not in available]
    return {**{key: row[key] for key in ("id", "book", "split", "chapter", "source")},
            "reference_text": target,
            "reference_prefix_decoded": target_prefix,
            "reference_token_ids": reference,
            "copy_screen": copy,
            "conditions": {condition: comparisons[condition] for condition in conditions_to_measure}}


def measure_case(model, row, score, keep_tail):
    reference = row["reference_token_ids"]
    absent = row["copy_screen"]["positions_absent_from_sources_and_common"]
    vocabulary_size = None
    for result in row["conditions"].values():
        measured, vocabulary_size = score(model, "cpu", result["input_token_ids"], reference,
                                          TARGET_TOKENS, keep_tail)
        values = [-nll for nll in measured["position_nll_nats"]]
        result.update(token_log_probs=values, mean_log_prob_16=mean(values[:16]),
                      mean_log_prob_32=mean(values), mean_log_prob_absent=mean([values[i] for i in absent]))
    return vocabulary_size


def checkpoint_identity(path):
    manifest = load(path / "atlas-source.json")
    files = {}
    for item in manifest["files"]:
        current = path / item["name"]
        if current.stat().st_size != item["size"] or path_hash(current) != item["sha256"]:
            raise ValueError(f"checkpoint file does not match snapshot manifest: {current}")
        files[item["name"]] = item["sha256"]
    if files["model.safetensors"] != CHECKPOINT_SHA256:
        raise ValueError("the parent differs from the prescribed Qwen2.5 checkpoint")
    return {"path": str(path.resolve()), "repository": manifest["repository"], "revision": manifest["revision"],
            "files_sha256": files, "manifest_sha256": path_hash(path / "atlas-source.json")}


def score_rows(rows, model_path, threads, provenance, conditions_to_measure):
    import torch
    import transformers
    from atlas_runtime.adapters import load as load_atlas_model
    from atlas_runtime.loop_reference import reference_logits, score

    started = time.perf_counter()
    executor_hash = path_hash(Path(__file__))
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    identity = checkpoint_identity(model_path)
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    prepared = [prepare(tokenizer, row, conditions_to_measure) for row in rows]
    loaded = load_atlas_model(str(model_path.resolve()), device="cpu", dtype=torch.bfloat16,
                              local_files_only=True, trust_remote_code=False)
    try:
        model = loaded.model.requires_grad_(False)
        keep_tail = "logits_to_keep" in inspect.signature(model.forward).parameters
        elapsed = time.perf_counter()
        with torch.inference_mode():
            for row in prepared:
                row["vocabulary_size"] = measure_case(model, row, score, keep_tail)
                print(f"{row['split']} {row['id']}: measured {len(conditions_to_measure)} paired prefixes", flush=True)
        device_dtype = str(next(model.parameters()).dtype)
        model_type = type(model).__name__
        observed_seconds = time.perf_counter() - elapsed
    finally:
        loaded.close()
    scoring_source = Path(inspect.getsourcefile(reference_logits))
    return {
        "schema_version": 1,
        "protocol": {
            "conditions": list(conditions_to_measure), "condition_bits": ["H", "P"], "target_tokens": TARGET_TOKENS,
            "prefix": "raw, fixed headings, independently tokenized, empty source slots when hidden",
            "target": "same original author opening and token IDs for all conditions, teacher forced",
            "observation": "log p(author token | rendered input, earlier author tokens), natural logarithm",
            "noncopy_scope": "target token IDs absent in every rendered prompt; subtoken, boundary, meaning and recall remain possible",
            "control_scope": "source visibility also changes length, absolute positions, and source-to-readout distance",
            "score": "atlas_runtime.loop_reference.score",
            "threads": torch.get_num_threads(), "interop_threads": torch.get_num_interop_threads(),
            "device": "cpu", "dtype": device_dtype, "keep_tail": keep_tail,
            "model_class": model_type, "torch": torch.__version__, "transformers": transformers.__version__,
            "python": platform.python_version(), "executor_sha256": executor_hash,
            "atlas_score_sha256": path_hash(scoring_source),
        },
        "checkpoint": identity,
        "provenance": provenance,
        "rows": prepared,
        "exclusions": [],
        "resource_use": {"forward_calls": len(prepared) * len(conditions_to_measure),
                         "target_token_log_probabilities": len(prepared) * len(conditions_to_measure) * TARGET_TOKENS,
                         "observation_seconds": observed_seconds, "total_seconds": time.perf_counter() - started},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("development", "prepare-fresh", "fresh-disclose", "fresh-audit",
                                          "old-test", "repetition"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--threads", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument("--fresh-panel", type=Path, default=WORK / "fresh_panel_v2.json")
    parser.add_argument("--fresh-panel-sha256")
    parser.add_argument("--freeze-receipt", type=Path)
    parser.add_argument("--freeze-sha256")
    parser.add_argument("--disclosed", type=Path)
    parser.add_argument("--disclosed-sha256")
    parser.add_argument("--prediction", type=Path)
    parser.add_argument("--prediction-sha256")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--sft-root", type=Path, required=True,
                        help="Historical SFT package root supplied by the caller")
    parser.add_argument("--books-root", type=Path, required=True,
                        help="Source-book root supplied by the caller")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("output already exists")
    if args.phase == "prepare-fresh":
        write(args.out, build_fresh(args.sft_root, args.books_root))
        print(json.dumps({"fresh_panel_sha256": path_hash(args.out)}))
        return
    if args.phase != "development" and (args.freeze_receipt is None or not args.freeze_sha256):
        parser.error("held-out measurements require a frozen predictor receipt and its SHA-256")
    if args.limit is not None and (args.phase != "development" or args.limit < 1):
        parser.error("--limit is available only for bounded development probes")
    if args.phase.startswith("fresh-"):
        if not args.fresh_panel_sha256:
            parser.error("fresh testing requires the predeclared source panel SHA-256")
        panel_path = args.fresh_panel
        panel_hash = args.fresh_panel_sha256
    elif args.phase == "repetition":
        panel_path, panel_hash = OLD / "repetition_holdout.json", REPETITION_SHA256
    else:
        panel_path, panel_hash = OLD / "panel.json", MAIN_PANEL_SHA256
    provenance = {"phase": args.phase, "panel_path": str(panel_path.resolve()), "panel_sha256": panel_hash}
    if args.freeze_receipt is not None:
        load(args.freeze_receipt, args.freeze_sha256)
        provenance["freeze_receipt"] = {"path": str(args.freeze_receipt.resolve()), "sha256": args.freeze_sha256}
    rows = load(panel_path, panel_hash)["rows"]
    if args.phase == "development":
        rows = [row for row in rows if row["split"] in ("train", "dev")][:args.limit]
    elif args.phase == "old-test":
        rows = [row for row in rows if row["split"] == "test"]
    provenance["bounded_development_probe"] = args.limit is not None
    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("source panel must contain nonempty, unique SFT row identities")
    conditions = CONDITIONS
    if args.phase == "fresh-disclose":
        conditions = ("00", "01", "11")
    elif args.phase == "fresh-audit":
        if not (args.disclosed and args.disclosed_sha256 and args.prediction and args.prediction_sha256):
            parser.error("audit requires the disclosed observations and frozen predictions, both with SHA-256")
        disclosed = load(args.disclosed, args.disclosed_sha256)
        if (disclosed["provenance"]["phase"] != "fresh-disclose"
                or disclosed["provenance"]["panel_sha256"] != panel_hash
                or disclosed["provenance"]["freeze_receipt"]["sha256"] != args.freeze_sha256
                or disclosed["protocol"]["conditions"] != ["00", "01", "11"]
                or [row["id"] for row in disclosed["rows"]] != [row["id"] for row in rows]):
            raise ValueError("disclosure refers to a different source panel or frozen predictor")
        prediction = load(args.prediction, args.prediction_sha256)
        by_id = {row["id"]: row for row in rows}
        order = prediction["priority_order"]
        if len(order) != len(by_id) or set(order) != set(by_id):
            raise ValueError("prediction priority_order must contain every fresh row ID exactly once")
        rows = [by_id[row_id] for row_id in order]
        provenance["disclosed"] = {"path": str(args.disclosed.resolve()), "sha256": args.disclosed_sha256}
        provenance["prediction"] = {"path": str(args.prediction.resolve()), "sha256": args.prediction_sha256}
        provenance["execution_order"] = order
        conditions = ("10",)
    report = score_rows(rows, args.model, args.threads, provenance, conditions)
    write(args.out, report)
    print(json.dumps({"observation_sha256": path_hash(args.out), **report["resource_use"]}))


if __name__ == "__main__":
    main()
