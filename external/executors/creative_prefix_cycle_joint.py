"""Diagnose the frozen raw-prefix × generated-cycle-guard combination."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import torch

from .creative_operator_real import dump, file_digest, load, model_and_tokenizer
from .creative_prefix_representation import (GENERATE_TOKENS, TARGET_TOKENS, MODEL, THREADS, WORK, by_book, encode,
                                             identity as prefix_identity, means, metrics, prepare)
from . import creative_repetition_guard as guard


PREFIX = WORK / "prefix"
GUARD = WORK / "real/repetition"
BASELINE_HASH = "9320f12d920b58ef08af66acfcdb84ff90cfc7dafdb4042c8b6902f3137a3116"
GUARD_FREEZE_HASH = "f96f3a1401a2c3554162eec2818c31df5871406009475571df15b102f3e265c3"
REVIEW_HASH = "19cc4032c57079d90b712c964a1509d06cabbbda253bdb618634dd3e0209bee3"
REPRESENTATIONS = ("chat", "raw_sft")
POLICY = "cycle_1.5"


def inputs(args):
    audit = prefix_identity(args)
    baseline_path = args.prefix / "test.json"
    frozen_guard_path = args.guard / "freeze.json"
    review_path = args.prefix / "BLIND_REVIEW.md"
    if (file_digest(baseline_path) != BASELINE_HASH or file_digest(frozen_guard_path) != GUARD_FREEZE_HASH
            or file_digest(review_path) != REVIEW_HASH):
        raise ValueError("expected the frozen prefix readouts, blind review and separately selected guard")
    baseline = load(baseline_path)
    frozen = load(frozen_guard_path)
    if baseline["identity"] != audit or file_digest(args.guard / "dev.json") != frozen["digest"]:
        raise ValueError("evaluation identity changed after the source freeze")
    if (frozen["decision"]["dev_recommendation"] != POLICY or guard.WIDTH != 8 or guard.LOOKBACK != 96
            or guard.POLICIES[POLICY] != 1.5 or guard.__file__ is None
            or file_digest(Path(guard.__file__)) != frozen["identity"]["script"]):
        raise ValueError("expected the separately selected, unchanged 8/96 cycle penalty")
    binding = {"prefix_identity": audit, "source_test_sha256": BASELINE_HASH,
               "source_review_sha256": REVIEW_HASH, "guard_freeze_sha256": GUARD_FREEZE_HASH,
               "executor_sha256": file_digest(Path(__file__)),
               "representations": list(REPRESENTATIONS), "guard_strength_logit": 1.5,
               "guard_generated_cycle_tokens": 8, "guard_lookback_tokens": 96,
               "remaining_generation_assessment": "Same 9 cases previously evaluated. Equal or better on copy and repeat versus each single intervention, with at least one strict gain versus each and progress consistent with the known facts/outline.",
               "no_guard_readouts": "Exact paired references reused from same frozen model, ordered batch of 9 and greedy 96-token decode."}
    return binding, baseline


def summarize(rows, outputs):
    metrics_by_book = {book: means([outputs[row["id"]]["metrics"] for row in group])
                       for book, group in by_book(rows).items()}
    return {"macro": means(list(metrics_by_book.values())), "by_book": metrics_by_book, "outputs": outputs}


def profile(model, tokenizer, rows, representation, baseline):
    prepared = {row["id"]: prepare(tokenizer, row, representation, row["context"]) for row in rows}
    formatted = [SimpleNamespace(id=row["id"], book=row["book"], prefix=prepared[row["id"]][0]) for row in rows]
    original = baseline["profiles"][representation]
    if list(original["generation"]) != [r.id for r in formatted]:
        raise ValueError("baseline and guard do not use the same ordered batch")
    if any(len(r.prefix) != original["cases"][r.id]["prefix_tokens"] for r in formatted):
        raise ValueError("a prefill changed from the baseline")

    guarded = {r["id"]: r for r in guard.generate(model, tokenizer, formatted, (POLICY,),
                                                GENERATE_TOKENS, seed=94)}
    out = {}
    for arm, generated in (("none", original["generation"]), (POLICY, guarded)):
        records = {}
        for row in rows:
            ident = row["id"]
            text = generated[ident]["text"]
            ids = generated[ident]["tokens"]
            active = generated[ident].get("active_positions", [])
            measures = metrics(text, ids, prepared[ident][1], row["context"])
            measures["repeat_token_8gram"] = guard.repeats(ids, 8)
            measures["active_steps"] = len(active)
            records[ident] = {"text": text, "tokens": ids, "metrics": measures, "active_positions": active}
        out[f"{representation}+{arm}"] = summarize(rows, records)
        print(representation, arm, out[f"{representation}+{arm}"]["macro"], flush=True)
    return out


def compare(profiles):
    objective = ("copy20_char_fraction", "repeat_token_4gram", "repeat_token_8gram")
    joint = profiles["raw_sft+cycle_1.5"]["macro"]
    comparisons = {}
    for name in ("chat+cycle_1.5", "raw_sft+none"):
        single = profiles[name]["macro"]
        deltas = {metric: joint[metric] - single[metric] for metric in objective}
        comparisons[name] = {"joint_minus_single": deltas,
                             "dominates_mechanically": max(deltas.values()) <= 0 and min(deltas.values()) < 0}
    return comparisons


def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{args.phase}.json"
    if path.exists():
        raise FileExistsError(f"use a fresh output directory: {path}")
    binding, baseline = inputs(args)
    if args.phase == "protocol":
        dump(path, binding)
        return
    if load(args.out / "protocol.json") != binding:
        raise ValueError("joint diagnostic changed after protocol freeze")
    rows = load(args.holdout)["rows"]
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    model, tokenizer = model_and_tokenizer(args.model)
    profiles = {}
    for representation in REPRESENTATIONS:
        profiles.update(profile(model, tokenizer, rows, representation, baseline))
    gold = {}
    for row in rows:
        target = encode(tokenizer, row["target"])[:TARGET_TOKENS]
        gold[row["id"]] = {"positions": len(target),
                           "trigger_positions": [i for i in range(len(target)) if guard.continuing_tokens(target[:i])]}
    dump(path, {"identity": binding, "profiles": profiles, "mechanical_comparison": compare(profiles),
                "target_guard_trigger_checks": gold})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("protocol", "results"))
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--panel", type=Path, default=WORK / "panel.json")
    parser.add_argument("--holdout", type=Path, default=WORK / "repetition_holdout.json")
    parser.add_argument("--prefix", type=Path, default=PREFIX)
    parser.add_argument("--guard", type=Path, default=GUARD)
    parser.add_argument("--out", type=Path, default=PREFIX / "joint")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
