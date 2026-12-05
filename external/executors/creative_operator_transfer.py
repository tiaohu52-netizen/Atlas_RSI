"""Independent long-horizon, open-chat and archived-authorship audits of a frozen readout."""
from argparse import ArgumentParser
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import random

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from atlas_runtime.loop_reference import score
from .creative_context_evidence import Book, file_hash, measure_book, summarize, write_report
from .creative_operator_real import load_readout


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


@contextmanager
def active(model, readout):
    if readout is None:
        yield
        return
    transform, indices = readout
    def modify(_module, inputs, output):
        return output.float().index_add(-1, indices, transform(inputs[0]))
    hook = model.get_output_embeddings().register_forward_hook(modify)
    try:
        yield
    finally:
        hook.remove()


@torch.inference_mode()
def replies(model, tokenizer, histories, limit):
    sequences = [tokenizer.apply_chat_template(turns, tokenize=True, return_dict=False,
                                               add_generation_prompt=True) for turns in histories]
    batch = tokenizer.pad({"input_ids": sequences}, padding=True, return_tensors="pt")
    ends = sorted({tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>")})
    output = model.generate(**batch, do_sample=False, max_new_tokens=limit, eos_token_id=ends,
                            pad_token_id=tokenizer.pad_token_id)
    answers = []
    for tokens in output[:, batch.input_ids.shape[-1]:].tolist():
        stop = next((i for i, v in enumerate(tokens) if v in ends), len(tokens))
        answers.append({"text": tokenizer.decode(tokens[:stop]), "tokens": stop, "ended": stop < len(tokens)})
    return answers


def discussion(args, model, tokenizer, profiles, identity):
    cases = load(args.protocol.parent / "discussion_cases.json")
    histories = []
    for case in cases:
        path = args.originals / case["file"]
        if file_hash(path) != case["sha256"]:
            raise ValueError(f"Unexpected edition: {path}")
        lines = path.read_text(encoding="utf-8-sig").splitlines()
        passages = ["\n".join(lines[start - 1:end]).strip() for start, end in case["past_lines"]]
        histories.append([{"role": "system", "content": "你是和作者一起琢磨网文的搭档，用中文自然地交流。"},
                          {"role": "user", "content": "\n\n".join(passages + [case["ask"]])}])
    raw = {}
    for name, readout in profiles.items():
        with active(model, readout):
            chat = replies(model, tokenizer, histories, 160)
            follow = [h + [{"role": "assistant", "content": a["text"]},
                           {"role": "user", "content": "那就照你刚才谈的走法往下写一段，直接给正文。"}]
                      for h, a in zip(histories, chat, strict=True)]
            prose = replies(model, tokenizer, follow, 160)
        raw[name] = list(zip(chat, prose, strict=True))
    rng = random.Random(773)
    blind, key = [], {}
    for i, case in enumerate(cases):
        names = rng.sample(list(profiles), len(profiles))
        labels = dict(zip(("A", "B"), names, strict=True))
        key[case["book"]] = labels
        blind.append({"book": case["book"], "history": histories[i], "review": case["facts_for_review_only"],
                      "output": {letter: {"chat": raw[n][i][0], "prose": raw[n][i][1]}
                                 for letter, n in labels.items()}})
    write_report(args.out / "discussion_blind.json", blind)
    write_report(args.out / "discussion_key.json", {"identity": identity, "labels": key})


@torch.inference_mode()
def archive(args, model, tokenizer, profiles, identity):
    evidence = args.sft / "99_tmp"
    training = load(evidence / "部署态4125_5160_证据_20261003/generation_results.json")["records"]
    base = load(evidence / "裸基座_复读对照_证据_20261003/generation_results.json")["records"]
    sources = load(evidence / "文风与真人对照_证据_20261003/comparison_manifest.json")["releaseMatches"]
    release = args.sft / sources[0]["release_file"]
    indices = {r["release_line"]: r for r in sources}
    cases = []
    with release.open(encoding="utf-8-sig") as stream:
        for line, value in enumerate(stream, start=1):
            if line not in indices:
                continue
            origin, human = indices[line], json.loads(value)
            case_id = origin["case_id"]
            if human["sample_id"] != case_id or hashlib.sha256(human["target_text"].encode()).hexdigest() != origin["target_sha256"]:
                raise ValueError(f"Human passage source mismatch: {case_id}")
            alternatives = {"human": human["target_text"]}
            prompts = []
            for label, records in [("historical_parent", base), ("4125", training[0]), ("5160", training[1])]:
                row = next(row for row in records if row["case_id"] == case_id)
                prompts.append(row["request"]["prompt"])
                alternatives[label] = row["response"]["content"]
            if len(set(prompts)) != 1:
                raise ValueError(f"Unmatched historical prompts: {case_id}")
            prefix = tokenizer.encode(prompts[0], add_special_tokens=False)
            records = {}
            for label, text in alternatives.items():
                tokens = tokenizer.encode(text.strip("\ufeff \r\n"), add_special_tokens=False)[:96]
                digest = hashlib.sha256(text.encode()).hexdigest()
                if not tokens:
                    records[label] = {"tokens": 0, "nll": None, "repeat4": None,
                                      "status": "empty_archived_output", "source_string_sha256": digest}
                    continue
                readings = {}
                for name, readout in profiles.items():
                    with active(model, readout):
                        loss, _ = score(model, "cpu", prefix, tokens, 32, True)
                    readings[name] = loss["mean_nll_nats"]
                gram4 = [tuple(tokens[i:i + 4]) for i in range(len(tokens) - 3)]
                records[label] = {"tokens": len(tokens), "nll": readings,
                                  "repeat4": 1 - len(set(gram4)) / len(gram4) if gram4 else None,
                                  "source_string_sha256": digest}
            cases.append({"id": case_id, "release_line": line, "prompt_sha256": hashlib.sha256(prompts[0].encode()).hexdigest(),
                          "first_96_tokens": records})
    if len(cases) != len(sources):
        raise ValueError("Missing registered historical authorship comparison")
    write_report(args.out / "archived_authorship.json",
                 {"identity": identity, "release": str(release), "cases": cases,
                  "scope": "Actual authorship is known. Low next-token loss and few repetitions are proxies, not reader ratings."})


def run(args):
    torch.set_num_threads(args.threads)
    training_freeze = load(args.real / "freeze.json")
    context_freeze = load(args.protocol.parent / "selection.json")
    name = training_freeze["decision"]["challenger"]
    adapter = args.real / (name + ".safetensors")
    model_hash = file_hash(args.model / "model.safetensors")
    if (model_hash != context_freeze["identity"]["weight_sha256"] or
            model_hash != training_freeze["identity"]["model_paths_sha256"]["model.safetensors"] or
            file_hash(adapter) != training_freeze["adapter_sha256"][name] or
            file_hash(args.protocol) != context_freeze["identity"]["protocol_sha256"]):
        raise ValueError("Frozen model, adapter or context protocol does not match")
    identity = {"baseline": context_freeze["identity"], "training_freeze_sha256": file_hash(args.real / "freeze.json"),
                "context_selection_sha256": file_hash(args.protocol.parent / "selection.json"),
                "model": model_hash, "challenger": name, "adapter_sha256": file_hash(adapter),
                "script_sha256": file_hash(Path(__file__)), "case_spec_sha256": file_hash(args.protocol.parent / "discussion_cases.json")}
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, local_files_only=True).eval()
    profiles = {"parent": None, name: load_readout(adapter)}
    if args.part == "discussion":
        discussion(args, model, tokenizer, profiles, identity)
    elif args.part == "archive":
        archive(args, model, tokenizer, profiles, identity)
    else:
        protocol = load(args.protocol)
        books = {}
        strength = float(context_freeze["selected_strength"])
        with active(model, profiles[name]):
            for title in protocol["test_books"]:
                book = Book(args.sft / "01_source-clean", args.originals, title)
                books[title] = measure_book(book, model, tokenizer, protocol, sorted({0., strength}))
                print("frozen readout", title, flush=True)
        keys = sorted({"recent", "0", format(strength, "g")})
        write_report(args.out / "frozen_readout_test.json", {"identity": identity, "books": books,
                                                            "metrics": summarize(books, keys)})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=("discussion", "archive", "cross-chapter"), required=True)
    for field in ("model", "protocol", "sft", "originals", "real", "out"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    run(parser.parse_args())
