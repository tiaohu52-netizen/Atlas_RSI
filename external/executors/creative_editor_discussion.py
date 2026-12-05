"""Replay a frozen two-representation open creative discussion comparison."""

from argparse import ArgumentParser
from hashlib import file_digest, sha256
import json
from pathlib import Path
import random
import re
import time

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer


ARMS = ("chat_template", "natural_text_author_excerpt")


def digest(text):
    return sha256(text.encode("utf-8")).hexdigest()


def file_hash(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def source_lines(root, source):
    path = root / source["file"]
    if file_hash(path) != source["file_sha256"]:
        raise ValueError(f"Unexpected edition: {path}")
    return path.read_bytes().decode("utf-8-sig").splitlines(keepends=True)


def excerpt(lines, ranges):
    if any(not 1 <= lo <= hi <= len(lines) for lo, hi in ranges):
        raise ValueError("Source span outside the edition")
    return "".join("".join(lines[lo - 1:hi]) for lo, hi in ranges)


def load_material(root, protocol):
    source = protocol["discussion_excerpt"]
    lines = source_lines(root, source)
    theory = excerpt(lines, source["lines"])
    if lines[source["heading_line"] - 1].strip() != "完结感言" or digest(theory) != source["excerpt_sha256"]:
        raise ValueError("Author's afterword does not match the frozen excerpt")
    cases = []
    for row in protocol["cases"]:
        lines = source_lines(root, row)
        first, second = row["chapters"]
        h1, h2 = row["heading_lines"]
        (lo, hi), (start, stop) = row["lines"]
        if not (second == first + 1 and h1 < lo <= hi == h2 - 1 and h2 + 1 == start <= stop):
            raise ValueError("The excerpt must cross exactly one consecutive chapter boundary")
        headings = [re.match(r"\s*第(\d+)章", lines[h - 1]) for h in (h1, h2)]
        if not all(headings) or [int(m.group(1)) for m in headings] != [first, second]:
            raise ValueError("Chapter headings do not match the edition")
        if any(re.match(r"\s*第\d+章", line) for line in lines[lo - 1:hi] + lines[start - 1:stop]):
            raise ValueError("Unexpected chapter boundary in the author's text")
        context = excerpt(lines, row["lines"])
        cases.append({"book": row["book"], "author": row["author"], "chapters": row["chapters"],
                      "context": context, "source": {"file": row["file"], "encoding": "utf-8-sig",
                                                      "file_sha256": row["file_sha256"],
                                                      "lines_1based_inclusive": row["lines"],
                                                      "excerpt_sha256": digest(context)}})
    return theory, cases


def prompt(tokenizer, arm, case, protocol, theory, answer=None):
    request = case["context"] + "\n\n" + protocol["ask"]
    if arm == "chat_template":
        turns = [{"role": "system", "content": protocol["system"]},
                 {"role": "user", "content": request}]
        if answer is not None:
            turns.extend([{"role": "assistant", "content": answer},
                          {"role": "user", "content": protocol["follow"]}])
        return tokenizer.apply_chat_template(turns, tokenize=False, add_generation_prompt=True)
    if arm != "natural_text_author_excerpt":
        raise ValueError(f"Unknown representation: {arm}")
    source = protocol["discussion_excerpt"]
    prefix = (f"【写作随谈】\n{source['author']} {source['title']}\n{theory}\n\n"
              f"【连载正文】\n{case['context']}\n\n作者：{protocol['ask']}\n\n搭档：")
    if answer is not None:
        prefix += answer + f"\n\n作者：{protocol['follow']}\n\n正文："
    return prefix


@torch.inference_mode()
def generate(model, tokenizer, prompts, limit, ends):
    batch = tokenizer(prompts, add_special_tokens=False, padding=True, return_tensors="pt")
    result = model.generate(**batch, do_sample=False, max_new_tokens=limit, eos_token_id=ends,
                            pad_token_id=tokenizer.pad_token_id, repetition_penalty=1.0, use_cache=True)
    rows = []
    for text, mask, tokens in zip(prompts, batch.attention_mask, result[:, batch.input_ids.shape[-1]:].tolist(), strict=True):
        stop = next((i for i, v in enumerate(tokens) if v in ends), len(tokens))
        ids = tokens[:stop]
        rows.append({"text": tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False),
                     "tokens": len(ids), "ended": stop < len(tokens), "token_ids": ids,
                     "input_sha256": digest(text), "input_tokens": int(mask.sum())})
    return rows


def write_json(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def blind_row(result):
    return {field: result[field] for field in ("text", "tokens", "ended")}


def run(args):
    protocol = json.loads(args.protocol.read_bytes())
    if len(protocol["cases"]) != 2 or not 1 <= protocol["threads"] <= 2 or protocol["max_new_tokens"] <= 0:
        raise ValueError("The frozen comparison requires two books and 1–2 CPU threads")
    theory, cases = load_material(args.books, protocol)
    paths = {name: file_hash(args.model / name) for name in
             ("model.safetensors", "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json")}
    if paths["model.safetensors"] != protocol["model_sha256"]:
        raise ValueError("The local weights do not match the frozen base")
    args.out.mkdir(parents=True, exist_ok=True)
    blind_path, key_path = [args.out / f"discussion_{name}.json" for name in ("blind", "key")]
    if blind_path.exists() or key_path.exists():
        raise FileExistsError("Comparison artifacts already exist. Select a new output directory for a replay.")
    torch.set_num_threads(protocol["threads"])
    torch.set_num_interop_threads(1)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tokenizer.padding_side = "left"
    ends = sorted({tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>")})
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, local_files_only=True).eval()
    results = {}
    for arm in ARMS:
        start = time.perf_counter()
        first = [prompt(tokenizer, arm, case, protocol, theory) for case in cases]
        chat = generate(model, tokenizer, first, protocol["max_new_tokens"], ends)
        for row in chat:
            row["text_sha256"] = digest(row["text"])
        second = [prompt(tokenizer, arm, c, protocol, theory, row["text"])
                  for c, row in zip(cases, chat, strict=True)]
        prose = generate(model, tokenizer, second, protocol["max_new_tokens"], ends)
        for i, (row, answer) in enumerate(zip(prose, chat, strict=True)):
            if answer["text"] not in second[i]:
                raise ValueError("The actual first answer is missing from the continuation input")
            row["adopted_reply_sha256"] = answer["text_sha256"]
        results[arm] = {"wall_seconds": time.perf_counter() - start,
                        "cases": [{"chat": a, "prose": b} for a, b in zip(chat, prose, strict=True)]}
        print(f"Completed one representation for both books ({time.perf_counter() - start:.1f}s)", flush=True)
    order = random.Random(protocol["blind_seed"]).sample(ARMS, k=len(ARMS))
    labels, blind = {}, []
    for i, case in enumerate(cases):
        if i:
            order.reverse()
        labels[case["book"]] = dict(zip(("A", "B"), order, strict=True))
        blind.append({**case, "question": protocol["ask"], "adoption_request": protocol["follow"],
                      "output": {label: {stage: blind_row(value) for stage, value in results[arm]["cases"][i].items()}
                                 for label, arm in labels[case["book"]].items()}})
    write_json(blind_path, blind)
    write_json(key_path, {"labels": labels, "protocol_sha256": file_hash(args.protocol),
                          "blind_sha256": file_hash(blind_path), "script_sha256": file_hash(Path(__file__)),
                          "base_files_sha256": paths, "torch": str(torch.__version__),
                          "transformers": transformers.__version__, "device": "cpu", "precision": "bfloat16",
                          "stop_ids": ends, "arms": results, "discussion_excerpt": protocol["discussion_excerpt"]})


def main():
    parser = ArgumentParser(description=__doc__)
    for field in ("model", "books", "protocol", "out"):
        parser.add_argument("--" + field, type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
