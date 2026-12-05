"""Separate a passage's baseline readability from the support specific to its story context."""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from atlas_runtime.loop_reference import score
from .creative_context_evidence import Book, file_hash, measure_book, summarize, write_report


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def score_name(reference, beta):
    return reference + "@" + format(beta, "g")


@torch.inference_mode()
def reference_score(model, tokenizer, prompt, excerpt, limit):
    target = tokenizer.encode(excerpt, add_special_tokens=False)[:limit]
    loss, _ = score(model, "cpu", prompt, target, 32, True)
    return loss["mean_nll_nats"]


def add_reference(book, measured, model, tokenizer, protocol, rank_protocol, versions):
    original, ref = book.passage(rank_protocol["reference_chapter"], rank_protocol["reference_paragraph_quantile"])
    reference = tokenizer.encode(original, add_special_tokens=False)[:protocol["history_tokens_per_chapter"]]
    reference += tokenizer.encode("\n\n", add_special_tokens=False)
    for pair in measured["pairs"]:
        early_readings = {}
        for i, stage in enumerate(pair["stages"]):
            for j, future in enumerate(stage["future"]):
                text, actual_ref = book.passage(future["chapter"], protocol["future_paragraph_quantile"])
                if future["sha256"] != actual_ref["sha256"] or ref["original_line"] >= stage["history"][0]["original_line"]:
                    raise ValueError("Wrong target or non-prior reference passage")
                early_readings[(i, j)] = reference_score(
                    model, tokenizer, reference, text, protocol["future_tokens_per_chapter"])
        for row in pair["scores"]:
            values = row["nll"]
            early = early_readings[(row["candidate"], row["future_index"])]
            row["early_reference_nll"] = early
            for name, beta in versions:
                neutral = early if name == "early_same_book" else values["recent"]
                values[score_name(name, beta)] = values["0"] - beta * neutral
    measured["common_reference"] = ref
    return measured


def rank_metrics(books, versions):
    raw = summarize(books, [score_name(*v) for v in versions])
    for result in raw.values():
        for metrics in [result, *result["by_book"].values()]:
            # After subtraction these are ranking scores, not log probabilities.
            metrics["matched_rank_score"] = metrics.pop("matched_nll")
    return raw


def run(args):
    rank_protocol = load(args.out / "rank_protocol.json")
    base = load(args.out / "dev.json")
    protocol = base["protocol"]
    identity = dict(base["identity"], rank_protocol_sha256=file_hash(args.out / "rank_protocol.json"),
                    rank_script_sha256=file_hash(Path(__file__)), dev_input_sha256=file_hash(args.out / "dev.json"))
    if file_hash(args.model / "model.safetensors") != identity["weight_sha256"]:
        raise ValueError("Unexpected checkpoint")
    torch.set_num_threads(args.threads)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, local_files_only=True).eval()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    versions = [(name, beta) for name in rank_protocol["reference_options"] for beta in rank_protocol["beta"]]
    dev = {}
    for name, earlier in base["books"].items():
        book = Book(args.chapters, args.originals, name)
        if book.sha256 != earlier["original_sha256"]:
            raise ValueError(f"Changed original book: {name}")
        dev[name] = add_reference(book, earlier, model, tokenizer, protocol, rank_protocol, versions)
    dev_metrics = rank_metrics(dev, versions)
    def order(version):
        name, beta = version
        r = dev_metrics[score_name(name, beta)]
        return -r["pair_rate"], -r["side_rate"], beta, name != "early_same_book"
    reference, beta = min(versions, key=order)
    frozen = {"identity": identity, "reference": reference, "beta": beta, "dev_metrics": dev_metrics,
              "dev_books": dev, "protocol": rank_protocol}
    freeze = args.out / "rank_freeze.json"
    write_report(freeze, frozen)
    print("frozen", reference, beta, flush=True)
    test_names = rank_protocol["new_confirmation_books"]
    if set(test_names) & set(protocol["dev_books"] + protocol["test_books"]):
        raise ValueError("Confirmation books overlap previous comparisons")
    checked = list(dict.fromkeys([("early_same_book", 0.), (reference, beta)]))
    audit = {}
    for name in test_names:
        book = Book(args.chapters, args.originals, name)
        measured = measure_book(book, model, tokenizer, protocol, [0.])
        audit[name] = add_reference(book, measured, model, tokenizer, protocol, rank_protocol, checked)
        print("confirmed", name, flush=True)
    metrics = rank_metrics(audit, checked)
    write_report(args.out / "rank_audit.json", {"identity": identity, "freeze_sha256": file_hash(freeze),
                 "reference": reference, "beta": beta, "metrics": metrics, "books": audit})
    print({k: (v["pair_rate"], v["side_rate"]) for k, v in metrics.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("chapters", "originals", "model", "out"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    run(parser.parse_args())
