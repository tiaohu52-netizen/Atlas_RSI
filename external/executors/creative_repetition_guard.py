"""Protect against observed generated-token cycles on fresh human-book prompts."""

import argparse
import random
import statistics
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import torch
from transformers import LogitsProcessor

from .creative_operator_real import (HAN, by_book, dump, file_digest, load, load_readout,
                                     make_rows, means, model_and_tokenizer)


WIDTH = 8
LOOKBACK = 96
POLICIES = {"none": 0.0, "global_1.1": 1.1, "cycle_1.5": 1.5, "cycle_3": 3.0}
LOCAL = ("cycle_1.5", "cycle_3")


def continuing_tokens(generated, width=WIDTH, lookback=LOOKBACK):
    """Use only the generated region and two seen, nonoverlapping occurrences."""
    start = len(generated) - width
    if start < width:
        return ()
    suffix = generated[start:]
    return tuple(sorted({generated[i + width] for i in range(max(0, start - lookback), start - width + 1)
                         if generated[i:i + width] == suffix}))


def penalized_indices(policy, prompt, generated):
    if policy == "none":
        return ()
    if policy == "global_1.1":
        return tuple(sorted(set(prompt + generated)))
    return continuing_tokens(generated)


def penalty_patch(policy, selected):
    if policy == "global_1.1":
        factor = POLICIES[policy]
        return torch.where(selected < 0, selected * factor, selected / factor)
    return selected - POLICIES[policy]


class Penalize(LogitsProcessor):
    def __init__(self, assignments, prompt_width):
        self.assignments = assignments
        self.prompt_width = prompt_width

    def __call__(self, input_ids, scores):
        generated = input_ids[:, self.prompt_width:].tolist()
        for i, ((row, policy), body) in enumerate(zip(self.assignments, generated)):
            indices = penalized_indices(policy, row.prefix, body)
            if indices:
                scores[i, indices] = penalty_patch(policy, scores[i, indices])
        return scores


@contextmanager
def apply_readout(model, adapter):
    if adapter is None:
        yield
        return
    readout, indices = adapter

    def hook(_module, inputs, logits):
        return logits.float().index_add(-1, indices, readout(inputs[0]))

    handle = model.get_output_embeddings().register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


def repeats(ids, width):
    windows = [tuple(ids[i:i + width]) for i in range(len(ids) - width + 1)]
    return 1 - len(set(windows)) / len(windows) if windows else 0.0


@torch.inference_mode()
def generate(model, tokenizer, rows, policies, max_tokens, seed):
    assignments = [(row, policy) for row in rows for policy in policies]
    tokenizer.padding_side = "left"
    batch = tokenizer.pad({"input_ids": [row.prefix for row, _ in assignments]},
                          padding=True, return_tensors="pt")
    ends = {tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>")}
    width = batch["input_ids"].shape[1]
    torch.manual_seed(seed)
    outputs = model.generate(**batch, max_new_tokens=max_tokens, use_cache=True, do_sample=False,
                             logits_processor=[Penalize(assignments, width)],
                             pad_token_id=tokenizer.pad_token_id, eos_token_id=sorted(ends))
    records = []
    for (row, policy), emitted in zip(assignments, outputs[:, width:].tolist()):
        end = next((i for i, tid in enumerate(emitted) if tid in ends), len(emitted))
        tokens = emitted[:end]
        text = tokenizer.decode(tokens, skip_special_tokens=False)
        changes = [penalized_indices(policy, row.prefix, emitted[:i])
                   for i in range(end + int(end < len(emitted)))]
        measures = {"repeat_4gram": repeats(tokens, 4), "repeat_8gram": repeats(tokens, WIDTH),
                    "generated_tokens": len(tokens), "end_of_turn": int(end < len(emitted)),
                    "han_fraction": sum(len(s) for s in HAN.findall(text)) / max(1, sum(not c.isspace() for c in text)),
                    "active_steps": sum(bool(x) for x in changes),
                    "selected_penalized": sum(emitted[i] in changed for i, changed in enumerate(changes))}
        records.append({"id": row.id, "book": row.book, "policy": policy, "metrics": measures, "text": text,
                        "tokens": tokens, "active_positions": [i for i, x in enumerate(changes) if x]})
    return records


@torch.inference_mode()
def gold_score(model, tokenizer, row, policies):
    ids = torch.tensor([row.prefix + row.answer[:-1]])
    hidden = model.model(ids, use_cache=False).last_hidden_state[0, len(row.prefix) - 1:]
    source = model.get_output_embeddings()(hidden).float()
    targets = torch.tensor(row.answer)
    reference_z = source.logsumexp(1)
    reference_gold = source.gather(1, targets[:, None]).flatten()
    nll = reference_z - reference_gold
    results = {}
    for name in policies:
        hits = []
        after = nll.clone()
        active = 0
        total = 0.0
        for index, token in enumerate(row.answer):
            selected = penalized_indices(name, row.prefix, row.answer[:index])
            if not selected:
                continue
            active += 1
            original = source[index]
            changed = original.clone()
            changed[list(selected)] = penalty_patch(name, original[list(selected)])
            delta = float(original[token] - changed[token])
            after[index] = changed.logsumexp(0) - changed[token]
            if delta > 0:
                total += delta
                hits.append({"position": index, "target_token": token, "surface": row.target[slice(*row.offsets[index])],
                             "also_in_prompt": token in row.prefix, "logit_penalty": delta,
                             "delta_nll": float(after[index] - nll[index])})
        results[name] = {"token_count": len(row.answer), "nll": float(after.mean()),
                         "delta_nll": float((after - nll).mean()), "triggered_positions": active,
                         "gold_penalized_count": len(hits), "gold_penalized_fraction": len(hits) / len(row.answer),
                         "gold_mean_logit_penalty": total / len(row.answer), "hits": hits}
    return {"id": row.id, "book": row.book, "by_policy": results}


def check_gold_triggers(rows):
    return [{"id": row.id, "book": row.book, "token_count": len(row.answer),
             "triggers": sum(bool(continuing_tokens(row.answer[:i])) for i in range(len(row.answer))),
             "true_tokens_hit": sum(tid in continuing_tokens(row.answer[:i]) for i, tid in enumerate(row.answer))}
            for row in rows]


def generate_summary(records):
    result = {}
    original = {r["id"]: r["metrics"] for r in records if r["policy"] == "none"}
    for name in set(r["policy"] for r in records):
        paired = [r for r in records if r["policy"] == name]
        result[name] = {"macro": means(r["metrics"] for r in paired),
                        "changes": {r["id"]: {key: value - original[r["id"]][key]
                                              for key, value in r["metrics"].items()} for r in paired}}
    return result


def protect_summary(gold, policies):
    return {name: {"tokens": sum(row["by_policy"][name]["token_count"] for row in gold),
                   "triggered_positions": sum(row["by_policy"][name]["triggered_positions"] for row in gold),
                   "gold_penalized_count": sum(row["by_policy"][name]["gold_penalized_count"] for row in gold),
                   "mean_delta_nll": statistics.mean(row["by_policy"][name]["delta_nll"] for row in gold),
                   "max_chapter_delta_nll": max(row["by_policy"][name]["delta_nll"] for row in gold)}
            for name in policies}


def choose(summaries, protected):
    diagnostics = {}
    for name in LOCAL:
        p = protected[name]
        changes = [change for summary in summaries.values() for change in summary[name]["changes"].values()]
        removal = -statistics.mean(c["repeat_8gram"] for c in changes)
        diagnostics[name] = {"mean_repeat_8gram_improvement": removal,
                             "gold_penalized_fraction": p["gold_penalized_count"] / p["tokens"],
                             "pass": removal > .01 and p["gold_penalized_count"] / p["tokens"] <= .005
                             and p["mean_delta_nll"] <= .01 and p["max_chapter_delta_nll"] <= .04
                             and all(c["repeat_8gram"] <= .02 for c in changes)}
    admissible = [name for name in LOCAL if diagnostics[name]["pass"]]
    choose_among = admissible or list(LOCAL)
    strongest = max(diagnostics[name]["mean_repeat_8gram_improvement"] for name in choose_among)
    challenger = next(name for name in choose_among
                      if strongest - diagnostics[name]["mean_repeat_8gram_improvement"] <= .01)
    return {"challenger": challenger, "dev_recommendation": challenger if admissible else "none",
            "diagnostics": diagnostics}


def bindings(args):
    source = load(args.readouts / "freeze.json")
    adapters = {}
    for arm in ("group_floor", "group_floor_kl4"):
        digest = file_digest(args.readouts / (arm + ".safetensors"))
        if digest != source["adapter_sha256"][arm]:
            raise ValueError(f"Adaptation changed after training: {arm}")
        adapters[arm] = digest
    models = {key: file_digest(args.model / key) for key in source["identity"]["model_paths_sha256"]}
    if models != source["identity"]["model_paths_sha256"]:
        raise ValueError("The parent checkpoint changed after training")
    return {"adapters": adapters, "model": models, "training_panel": file_digest(args.panel),
            "script": file_digest(Path(__file__)),
            "source_execution": file_digest(Path(__file__).with_name("creative_operator_real.py")),
            "settings": {key: value for key, value in vars(args).items()
                         if key in ("seed", "answer_tokens", "prompt_tokens", "max_new", "threads")}}


def make_blind(path, generation, rows, seed):
    rng = random.Random(seed)
    blind = []
    keys = []
    by_id = {row.id: row for row in rows}
    for arm, records in generation.items():
        for key in by_id:
            case = by_id[key]
            order = rng.sample([r for r in records if r["id"] == key], len({r["policy"] for r in records}))
            labels = dict(zip("ABC", order))
            blind.append({"id": case.id, "book": case.book, "model_arm": arm,
                          "prompt_visible_to_model": case.visible,
                          "outputs": {letter: record["text"] for letter, record in labels.items()}})
            keys.append({"id": case.id, "model_arm": arm,
                         "labels": {letter: record["policy"] for letter, record in labels.items()}})
    dump(path / "blind.json", blind)
    dump(path / "blind_key.json", keys)


def run(args):
    started = time.perf_counter()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    target = args.out / f"{args.phase}.json"
    if target.exists():
        raise FileExistsError(f"Output already exists: {target}")
    freeze = args.out / "freeze.json"
    identity = bindings(args)
    earlier = load(args.panel)["rows"]
    if args.phase == "dev":
        raw = [row for row in earlier if row["split"] == "dev"]
        policies = tuple(POLICIES)
        generation_arms = ("group_floor", "group_floor_kl4")
        comparator = None
    else:
        frozen = load(freeze)
        if frozen["identity"] != identity or file_digest(args.out / "dev.json") != frozen["digest"]:
            raise ValueError("Guard changed after dev freeze")
        comparator = frozen["decision"]
        policies = ("none", "global_1.1", comparator["challenger"])
        raw = load(args.holdout)["rows"]
        if ({row["book"] for row in earlier} & {row["book"] for row in raw}
                or len({row["book"] for row in raw}) < 3 or any(row["split"] != "test" for row in raw)):
            raise ValueError("Require at least three new test books with no reused source books")
        generation_arms = ("parent", "group_floor_kl4")
    model, tokenizer = model_and_tokenizer(args.model)
    rows = make_rows(tokenizer, raw, args)
    adapt = {arm: load_readout(args.readouts / (arm + ".safetensors"))
             for arm in generation_arms if arm != "parent"}
    generation_rows = [cases[0] for cases in by_book(rows).values()]
    gold = {}
    generation = {}
    report = {"identity": identity, "schedule": {"policies": policies, "width": WIDTH, "lookback": LOOKBACK},
              "golds": {}, "generated": {}, "protection": {}}
    for arm in ("parent", "group_floor_kl4"):
        adapter = adapt.get(arm)
        with apply_readout(model, adapter):
            t0 = time.perf_counter()
            gold[arm] = [gold_score(model, tokenizer, row, policies) for row in rows]
        report["golds"][arm] = {"seconds": time.perf_counter() - t0, "records": gold[arm]}
        report["protection"][arm] = protect_summary(gold[arm], policies)
        print("gold", arm, report["protection"][arm], flush=True)
    for arm in generation_arms:
        with apply_readout(model, adapt.get(arm)):
            t0 = time.perf_counter()
            generation[arm] = generate(model, tokenizer, generation_rows, policies, args.max_new, args.seed)
        report["generated"][arm] = {"seconds": time.perf_counter() - t0, "records": generation[arm],
                                    "summaries": generate_summary(generation[arm])}
        print("generated", arm, {name: agg["macro"]["repeat_8gram"]
                                  for name, agg in report["generated"][arm]["summaries"].items()}, flush=True)
    if args.phase == "dev":
        training = make_rows(tokenizer, [row for row in earlier if row["split"] == "train"], args)
        report["training_gold_trigger_checks"] = check_gold_triggers(training)
        report["decision"] = choose({arm: value["summaries"] for arm, value in report["generated"].items()},
                                    report["protection"]["parent"])
    else:
        report["dev_decision"] = comparator
        report["test_panel_sha256"] = file_digest(args.holdout)
        make_blind(args.out, generation, generation_rows, args.seed)
        # Replay the largest already observed KL4 repeat separately from the independent test.
        previous = load(args.readouts / "test.json")["profiles"]["group_floor_kl4"]["generation"]["records"]
        case = max(previous, key=lambda row: row["metrics"]["repeat_4gram"])
        known = make_rows(tokenizer, [r for r in earlier if r["id"] == case["id"]], args)
        with apply_readout(model, adapt["group_floor_kl4"]):
            report["retrospective_known_loop"] = generate(model, tokenizer, known, policies, args.max_new, args.seed)
    report["elapsed_seconds"] = time.perf_counter() - started
    dump(target, report)
    if args.phase == "dev":
        dump(freeze, {"identity": identity, "decision": report["decision"], "digest": file_digest(target)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("dev", "test"))
    for name in ("panel", "model", "readouts", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--holdout", type=Path)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--prompt-tokens", type=int, default=640)
    parser.add_argument("--answer-tokens", type=int, default=224)
    parser.add_argument("--max-new", type=int, default=144)
    args = parser.parse_args()
    if args.phase == "test" and args.holdout is None:
        parser.error("--holdout is required for test")
    run(args)
