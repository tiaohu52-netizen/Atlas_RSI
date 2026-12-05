"""Compare chat formatting and raw causal prefixes on frozen Chinese fiction panels."""

import argparse
from collections import defaultdict
import random
import re
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import transformers

from .creative_decision_study import file_digest
from .creative_operator_real import dump, load, model_and_tokenizer, prefix_with


ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "work/creative-operator-balance-20261123"
MODEL = ROOT / "work/models/Qwen2.5-0.5B/060db6499f32faf8b98477b0a26969ef7d8b9987"
PANEL_HASH = "643e69c767a551ad8ba879030b97f19cef57af79ea41079442b267bae865be5a"
HOLDOUT_HASH = "a66162153f41129c3b68672250a9318225672db351b94562cb40f9b60fa48803"
MODEL_HASH = "88c142557820ccad55bb59756bfcfcf891de9cc6202816bd346445188a0ed342"
TOKENIZER_HASH = "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"
PROMPT_TOKENS = 640
TARGET_TOKENS = 96
GENERATE_TOKENS = 96
THREADS = 2
ORDINARY = ("chat", "raw_sft", "raw_context")
BOUNDARY = "raw_sft_lf"
METADATA = re.compile(r"Assistant:|\[框架\]|【章纲开端】|【文风要求】|【上一章结尾】|<\|im_start\|>")
NLL_SLACK = .05
SWAP_SLACK = .03
MIN_MECHANICAL_GAIN = .10


def encode(tokenizer, text):
    return tokenizer.encode(text, add_special_tokens=False)


def prepare(tokenizer, row, arm, context):
    prompt = row["prompt"].replace(row["context"], context, 1)
    chat_ids, visible, clipped = prefix_with(tokenizer, prompt, context, PROMPT_TOKENS)
    if clipped or visible != prompt or not visible.endswith(context):
        raise ValueError(f"Full matched content does not fit for {row['id']}")
    if arm == "chat":
        rendered = tokenizer.apply_chat_template([{"role": "user", "content": visible}],
                                                 tokenize=False, add_generation_prompt=True)
        return chat_ids, visible, rendered
    raw = context if arm == "raw_context" else visible
    if arm == BOUNDARY:
        raw += "\n"
    return encode(tokenizer, raw), raw, raw


def token_ngrams(ids, width):
    return [tuple(ids[start:start + width]) for start in range(len(ids) - width + 1)]


def nonspace(text):
    return re.sub(r"\s+", "", text)


def copy_features(text, source, width=20):
    prose, original = map(nonspace, (text, source))
    covered = set()
    for start in range(len(prose) - width + 1):
        if prose[start:start + width] in original:
            covered.update(range(start, start + width))
    longest = width if covered else 0
    while covered and any(prose[pos:pos + longest + 1] in original
                          for pos in covered if pos + longest < len(prose)):
        longest += 1
    return len(covered) / max(1, len(prose)), longest


def metrics(text, ids, visible, context):
    all_grams = token_ngrams(ids, 4)
    copy_share, copy_span = copy_features(text, visible)
    context_share, context_span = copy_features(text, context)
    return {"copy20_char_fraction": copy_share, "longest_input_copy_at_least20": copy_span,
            "context_copy20_char_fraction": context_share, "longest_context_copy_at_least20": context_span,
            "repeat_token_4gram": 1 - len(set(all_grams)) / len(all_grams) if all_grams else 0.0,
            "prompt_markup": int(bool(METADATA.search(text))), "generated_tokens": len(ids)}


def by_book(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["book"]].append(row)
    return {book: sorted(group, key=lambda row: int(row["chapter"])) for book, group in sorted(groups.items())}


def means(rows):
    return {key: statistics.mean(row[key] for row in rows) for key in rows[0]}


@torch.inference_mode()
def loss(model, prefix, target):
    seq = torch.tensor([prefix + target], dtype=torch.long)
    hidden = model.model(input_ids=seq, use_cache=False).last_hidden_state[:, len(prefix) - 1:-1, :]
    logits = model.lm_head(hidden)[0].float()
    nll = F.cross_entropy(logits, torch.tensor(target), reduction="none").tolist()
    return {"nll": statistics.mean(nll), "first_token_nll": nll[0], "first_8_token_nll": statistics.mean(nll[:8])}


@torch.inference_mode()
def generate(model, tokenizer, rows, prefixes):
    tokenizer.padding_side = "left"
    stop = {tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>")}
    batch = tokenizer.pad({"input_ids": [prefixes[row["id"]][0] for row in rows]},
                          padding=True, return_tensors="pt")
    result = model.generate(**batch, do_sample=False, use_cache=True, max_new_tokens=GENERATE_TOKENS,
                            eos_token_id=sorted(stop), pad_token_id=tokenizer.pad_token_id)
    records = {}
    for row, decoded in zip(rows, result[:, batch.input_ids.shape[1]:].tolist()):
        end = next((i for i, token in enumerate(decoded) if token in stop), len(decoded))
        tokens = decoded[:end]
        text = tokenizer.decode(tokens, skip_special_tokens=False)
        records[row["id"]] = {"text": text, "tokens": tokens, "ended": end < len(decoded),
                              "metrics": metrics(text, tokens, prefixes[row["id"]][1], row["context"])}
    return records


def measure(model, tokenizer, rows, arm):
    started = time.perf_counter()
    prefixes = {row["id"]: prepare(tokenizer, row, arm, row["context"]) for row in rows}
    targets = {row["id"]: encode(tokenizer, row["target"])[:TARGET_TOKENS] for row in rows}
    cases = {}
    for row in rows:
        ident = row["id"]
        prefix, _, rendered = prefixes[ident]
        adjacent_target = row["target"][:32]
        separately_encoded = prefix + encode(tokenizer, adjacent_target)
        cases[ident] = {**loss(model, prefix, targets[ident]), "prefix_tokens": len(prefix),
                        "target_tokens": len(targets[ident]), "prefix_tail": rendered[-32:],
                        "first_32_chars_join_tokenization_equal": separately_encoded ==
                        encode(tokenizer, rendered + adjacent_target)}
    swaps = []
    groups = by_book(rows)
    for book, group in groups.items():
        for pair in zip(group, group[1:]):
            for row, sibling in (pair, pair[::-1]):
                ident = row["id"]
                pref, _, _ = prepare(tokenizer, row, arm, sibling["context"])
                wrong = loss(model, pref, targets[ident])["nll"]
                own = cases[ident]["nll"]
                swaps.append({"book": book, "id": ident, "swap": sibling["id"], "nll_correct": own,
                              "nll_wrong": wrong, "contrast": wrong - own, "wrong_prefix_tokens": len(pref)})
    outputs = generate(model, tokenizer, rows, prefixes)
    books = {}
    for book, group in groups.items():
        ids = [row["id"] for row in group]
        books[book] = {**means([{k: cases[i][k] for k in ("nll", "first_token_nll", "first_8_token_nll")}
                                for i in ids]),
                       "contrast": statistics.mean(item["contrast"] for item in swaps if item["book"] == book),
                       **means([outputs[i]["metrics"] for i in ids])}
    result = {"macro": means(list(books.values())), "books": books, "cases": cases, "swaps": swaps,
              "generation": outputs, "elapsed_seconds": time.perf_counter() - started}
    print(arm, result["macro"], round(result["elapsed_seconds"], 1), flush=True)
    return result


def select(profiles):
    baseline = profiles["chat"]["macro"]
    candidates = {}
    for arm in ("raw_sft", BOUNDARY):
        current = profiles[arm]["macro"]
        differences = {name: current[name] - baseline[name] for name in baseline}
        mechanical_gain = (-differences["copy20_char_fraction"] - differences["repeat_token_4gram"]) / 2
        failures = []
        if differences["nll"] > NLL_SLACK:
            failures.append("nll")
        if differences["contrast"] < -SWAP_SLACK:
            failures.append("conditional_sensitivity")
        if mechanical_gain < MIN_MECHANICAL_GAIN:
            failures.append("mechanical_gain")
        if (differences["copy20_char_fraction"] > .05 or differences["repeat_token_4gram"] > .05
                or differences["prompt_markup"] > 0 or current["generated_tokens"] < 72):
            failures.append("other_generation_guard")
        candidates[arm] = {"differences": differences, "mechanical_gain": mechanical_gain, "failures": failures}
    eligible = [name for name, item in candidates.items() if not item["failures"]]
    contender = max(eligible, key=lambda name: (candidates[name]["mechanical_gain"],
                                                -candidates[name]["differences"]["nll"])) if eligible else None
    return {"challenger": contender, "fallback": "chat", "candidates": candidates,
            "adoption_requires_blind_assessment": True,
            "context_only_can_win": False}


def identity(args):
    source_files = (Path(__file__), Path(__file__).with_name("creative_operator_real.py"),
                    Path(__file__).with_name("creative_decision_study.py"))
    revision = {f.name: file_digest(f) for f in sorted(args.model.iterdir()) if f.is_file()}
    if revision.get("model.safetensors") != MODEL_HASH or revision.get("tokenizer.json") != TOKENIZER_HASH:
        raise ValueError("weights and tokenizer must match the previous model study")
    inputs = {"main": file_digest(args.panel), "holdout": file_digest(args.holdout)}
    if inputs != {"main": PANEL_HASH, "holdout": HOLDOUT_HASH}:
        raise ValueError("expected the already-frozen development and holdout panels")
    return {"inputs": inputs, "model": revision, "code": {f.name: file_digest(f) for f in source_files},
            "torch": torch.__version__, "transformers": transformers.__version__, "precision": "bfloat16",
            "device": "cpu", "threads": THREADS, "prompt_tokens": PROMPT_TOKENS, "target_tokens": TARGET_TOKENS,
            "generate_tokens": GENERATE_TOKENS, "decode": "greedy", "blind_seed": 94,
            "dev_arms": list(ORDINARY) + [BOUNDARY], "required_test_arms": list(ORDINARY),
            "arms": {"chat": "original chat template, full SFT payload", "raw_sft": "same full payload, no chat shell",
                     "raw_context": "only the author's preceding ending", BOUNDARY: "full raw payload plus one LF"},
            "dev_guards": {"nll_slack": NLL_SLACK, "swap_slack": SWAP_SLACK,
                           "minimum_mean_copy_and_repeat_gain": MIN_MECHANICAL_GAIN,
                           "excess_copy_or_repeat_slack": .05, "minimum_generated_tokens": 72,
                           "excess_markup_slack": 0}}


def blind(out, rows, profiles):
    rng = random.Random(94)
    bundle, key = [], {}
    for row in rows:
        ident = row["id"]
        names = rng.sample(list(profiles), len(profiles))
        key[ident] = dict(zip("ABCD", names))
        bundle.append({"id": ident, "book": row["book"], "chapter": row["chapter"],
                       "intended_task_prompt": row["prompt"], "previous_chapter_ending": row["context"],
                       "outputs": {label: profiles[arm]["generation"][ident]["text"]
                                   for label, arm in key[ident].items()}})
    dump(out / "blind.json", bundle)
    dump(out / "blind_key.json", key)


def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    result_path = args.out / f"{args.phase}.json"
    if result_path.exists():
        raise FileExistsError(f"Use a fresh output directory for an independent rerun: {result_path}")
    audit = identity(args)
    if args.phase == "protocol":
        dump(result_path, audit)
        return
    if load(args.out / "protocol.json") != audit:
        raise ValueError("the protocol, checkpoint, code or sources changed after precommitment")
    frozen = None
    initial = load(args.panel)["rows"]
    if args.phase == "dev":
        rows = [row for row in initial if row["split"] == "dev"]
        arms = list(ORDINARY) + [BOUNDARY]
    else:
        frozen = load(args.out / "freeze.json")
        if frozen["identity"] != audit or frozen["dev_sha256"] != file_digest(args.out / "dev.json"):
            raise ValueError("the dev decision changed after freezing")
        rows = load(args.holdout)["rows"]
        if {r["split"] for r in rows} != {"test"} or {r["book"] for r in rows} & {r["book"] for r in initial}:
            raise ValueError("expected the independent books for test")
        arms = list(ORDINARY)
        if frozen["decision"]["challenger"] == BOUNDARY:
            arms.append(BOUNDARY)
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    model, tokenizer = model_and_tokenizer(args.model)
    report = {"identity": audit, "phase": args.phase,
              "chat_template_sample": prepare(tokenizer, rows[0], "chat", rows[0]["context"])[2],
              "profiles": {arm: measure(model, tokenizer, rows, arm) for arm in arms}}
    dump(result_path, report)
    if frozen is None:
        decision = select(report["profiles"])
        dump(args.out / "freeze.json", {"identity": audit, "dev_sha256": file_digest(result_path),
                                       "decision": decision})
    else:
        blind(args.out, rows, report["profiles"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("protocol", "dev", "test"))
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--panel", type=Path, default=WORK / "panel.json")
    parser.add_argument("--holdout", type=Path, default=WORK / "repetition_holdout.json")
    parser.add_argument("--out", type=Path, default=WORK / "prefix")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
