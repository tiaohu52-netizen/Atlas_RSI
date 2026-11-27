"""Select by source IDs before any model forward and tokenize only original reference data."""

from collections import Counter
import argparse
import hashlib
import heapq
import json
from pathlib import Path
import subprocess
import sys

def sha(data):
    return hashlib.sha256(data).hexdigest()


def text_hash(text):
    return sha(text.encode("utf8"))


def rank(protocol, *pieces):
    return text_hash("\0".join((protocol["seed"], *pieces)))


def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def table_rows(parquet, columns):
    i = 0
    for batch in parquet.iter_batches(batch_size=1024, columns=columns):
        for row in batch.to_pylist():
            yield i, row
            i += 1


def selected_sft(parquet, name, protocol, excluded):
    representatives = {}
    fields = ["task", "dataset", "instruction", "response", "id", "parent_id"]
    for i, row in table_rows(parquet, fields):
        if row["task"] not in protocol["sft_tasks"] or not all(
            isinstance(row[k], str) and row[k].strip() for k in fields
        ):
            continue
        parent = row["parent_id"]
        key = (row["task"], parent)
        priority = rank(protocol, "variant", row["id"])
        if key in representatives and representatives[key][0] <= priority:
            continue
        representatives[key] = (
            priority,
            i,
            rank(protocol, "parent", row["task"], parent),
            row["id"].split("_", 1)[0],
            text_hash(" ".join(row["instruction"].split())),
        )
    old = [r for r in excluded if r["panel"] == "sft"]
    seen_parent = {r["unit"] for r in old}
    seen_tree = {r["tree"] for r in old}
    seen_prompt = {r["normalized_prompt_sha256"] for r in old}
    selected = {}
    counts = Counter()
    for (group, parent), (_, index, _, tree, prompt) in sorted(
        representatives.items(), key=lambda x: x[1][2]
    ):
        if (
            counts[group] >= protocol["sft_per_task"]
            or parent in seen_parent
            or tree in seen_tree
            or prompt in seen_prompt
        ):
            continue
        selected[index] = (tree, prompt)
        counts[group] += 1
        seen_parent.add(parent)
        seen_tree.add(tree)
        seen_prompt.add(prompt)
        if sum(counts.values()) == len(protocol["sft_tasks"]) * protocol["sft_per_task"]:
            break
    if any(counts[g] != protocol["sft_per_task"] for g in protocol["sft_tasks"]):
        raise ValueError("insufficient unique SFT parents")
    for i, row in table_rows(parquet, fields):
        if i not in selected:
            continue
        tree, prompt = selected[i]
        yield dict(
            id=row["id"],
            unit=row["parent_id"],
            tree=tree,
            normalized_prompt_sha256=prompt,
            panel="sft",
            group=row["task"],
            origin=row["dataset"],
            file=name,
            row=i,
            prompt=row["instruction"],
            response=row["response"],
        )


def selected_documents(parquet, name, previous_texts, protocol, excluded):
    ids = {r["unit"] for r in excluded if r["panel"] == "corpus"}
    old_content = {r["content_sha256"] for r in excluded if r["panel"] == "corpus"}

    def population():
        for i, row in table_rows(parquet, parquet.schema_arrow.names):
            content = row["content"]
            if not isinstance(content, str) or not content.strip():
                continue
            full = text_hash(content)
            normalized = text_hash(" ".join(content.split()))
            uid = str(row.get("uid") or full)
            if uid in ids or full in old_content or normalized in previous_texts:
                continue
            ids.add(uid)
            previous_texts.add(normalized)
            yield (
                rank(protocol, "source", name, uid),
                dict(
                    id=name + "/" + uid,
                    unit=uid,
                    panel="corpus",
                    group=Path(name).stem,
                    origin=name,
                    file=name,
                    row=i,
                    content=content,
                ),
            )

    chosen = heapq.nsmallest(protocol["documents_per_shard"], population(), key=lambda v: v[0])
    if len(chosen) != protocol["documents_per_shard"]:
        raise ValueError("insufficient distinct documents")
    yield from (c for h, c in chosen)


def extract(data_dir, sources, protocol, excluded):
    import pyarrow.parquet as pq

    selected = []
    seen = set()
    for name, source in sources.items():
        path = data_dir / name
        if file_hash(path) != source["sha256"]:
            raise ValueError(f"source bytes differ: {name}")
        data = pq.ParquetFile(path)
        if data.metadata.num_rows != source["rows"]:
            raise ValueError(f"source rows differ: {name}")
        if {"task", "instruction", "response", "parent_id"} <= set(data.schema_arrow.names):
            subset = list(selected_sft(data, name, protocol, excluded))
            for row in subset:
                seen.add(text_hash(" ".join(row["prompt"].split())))
                seen.add(text_hash(" ".join(row["response"].split())))
        else:
            subset = list(selected_documents(data, name, seen, protocol, excluded))
        selected.extend(subset)
    return sorted(selected, key=lambda row: rank(protocol, "order", row["file"], row["id"]))


def tokenize(rows, model, protocol):
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer

    chat = AutoTokenizer.from_pretrained(
        str(model), local_files_only=True, trust_remote_code=True, fix_mistral_regex=False
    )
    tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
    encode = lambda s: tokenizer.encode(s, add_special_tokens=False).ids
    out = []
    for item in rows:
        r = dict(item)
        if r["panel"] == "sft":
            prompt = r.pop("prompt")
            response = r.pop("response")
            rendered = chat.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            prefix = encode(rendered)
            target = encode(response)
            r.update(
                source_prompt_sha256=text_hash(prompt),
                source_response_sha256=text_hash(response),
                rendered_prompt_sha256=text_hash(rendered),
                response_roundtrip_exact=tokenizer.decode(target, skip_special_tokens=False)
                == response,
            )
        else:
            content = r.pop("content")
            seq = encode(content)
            if len(seq) < 2:
                raise ValueError(f"selected document has no conditional target: {r['id']}")
            left = min(protocol["corpus_prefix_cap"], len(seq) // 2)
            right = min(protocol["corpus_target_cap"], len(seq) - left)
            start = int(rank(protocol, "offset", r["file"], r["id"]), 16) % (
                len(seq) - left - right + 1
            )
            prefix, target = seq[start : start + left], seq[start + left : start + left + right]
            r.update(content_sha256=text_hash(content), source_tokens=len(seq), start_token=start)
        if not prefix or not target:
            raise ValueError(f"empty selected prompt or target: {r['id']}")
        out.append(dict(r, prefix_ids=prefix, target_ids=target))
    return out


def prepare(args, protocol, sources):
    if not __package__:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from atlas_runtime.contract.generated import schema_id

    here = args.out.resolve()
    here.mkdir(exist_ok=True, parents=True)
    raw = subprocess.run(
        [
            args.reader_python,
            "-B",
            str(Path(__file__).resolve()),
            "--extract",
            "--sources",
            str(args.sources),
            "--protocol",
            str(args.protocol),
            *[a for path in args.exclude for a in ("--exclude", str(path))],
            "--data-dir",
            str(args.data_dir),
        ],
        capture_output=True,
        check=False,
    )
    if raw.returncode:
        raise RuntimeError(raw.stderr.decode(errors="replace")[-1600:])
    examples = json.loads(raw.stdout)
    rows = tokenize(examples, args.model, protocol)
    manifest = [
        {k: v for k, v in r.items() if k not in ("prefix_ids", "target_ids")}
        | {"prefix_tokens": len(r["prefix_ids"]), "target_tokens": len(r["target_ids"])}
        for r in rows
    ]
    data = b"".join(
        (json.dumps(r, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n").encode()
        for r in rows
    )
    encoded = here / "reference-tokens.jsonl"
    parent_task = json.loads(args.from_task.read_text(encoding="utf8"))
    study = parent_task["steps"][0]["request"]["study"]
    cfg = {
        k: study[k]
        for k in (
            "device",
            "model",
            "root_digest",
            "versions",
            "max_regions",
            "max_elements",
            "fingerprint_chunk_bytes",
        )
    }
    template_model = Path(cfg["model"].removeprefix("hf:")).resolve()
    distinct_tokenizer_directory = template_model != args.model.resolve()
    if distinct_tokenizer_directory:
        if not template_model.is_dir() or tokenize(examples, template_model, protocol) != rows:
            raise ValueError(
                "the two checkpoint directories do not reproduce the same external token sequences"
            )
        for name, expected in study.get("tokenizer", {}).items():
            if (
                not (args.model / name).is_file()
                or file_hash(args.model / name) != expected
                or file_hash(template_model / name) != expected
            ):
                raise ValueError(
                    "frozen tokenizer assets differ between the checkpoint directories: " + name
                )
    cfg.update(
        loop_count=protocol["loop_count"],
        position_chunk=protocol["position_chunk"],
        reference_corpus=dict(path=str(encoded), sha256=sha(data)),
        protocol=protocol,
        sources=sources,
        tokenizer={
            p.name: file_hash(p)
            for p in (
                args.model / "tokenizer.json",
                args.model / "tokenizer_config.json",
                args.model / "chat_template.jinja",
            )
            if p.is_file()
        },
    )
    task = {"schema": parent_task["schema"]} if "schema" in parent_task else {}
    task.update(
        id=protocol["id"],
        goal="Compare two frozen edits against external reference tokens at the same compute.",
        budget=1,
        steps=[
            dict(
                id="external_reference",
                kind="worker",
                actor="Atlas",
                reason="Score the same observed targets in both arms",
                options={"device": cfg["device"]},
                output_schema=schema_id("loop_reference_likelihood"),
                request=dict(op="loop_distribution", id=protocol["id"], study=cfg),
            )
        ],
    )
    files = [
        ("reference-tokens.jsonl", data),
        ("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2).encode()),
        ("task.json", json.dumps(task, ensure_ascii=False, indent=2).encode()),
    ]
    missing = []
    for name, content in files:
        path = here / name
        if path.exists():
            if path.read_bytes() != content:
                raise ValueError(f"frozen {name} differs from the replayed source")
        elif args.verify_inputs:
            raise FileNotFoundError(path)
        else:
            missing.append((path, content))
    written = []
    try:
        for path, content in missing:
            with path.open("xb") as f:
                written.append(path)
                f.write(content)
    except BaseException:
        for path in written:
            path.unlink(missing_ok=True)
        raise
    if args.verify_inputs:
        proof = dict(
            source_files={n: s["sha256"] for n, s in sources.items()},
            units=len(rows),
            tokenizer=cfg["tokenizer"],
            replayed_manifest_sha256=sha(data),
            target_positions=sum(len(r["target_ids"]) for r in rows),
            exact_bytes=True,
        )
        if distinct_tokenizer_directory:
            proof["matching_tokenizer_directories"] = [
                str(template_model),
                str(args.model.resolve()),
            ]
        (here / "source-verification.json").write_text(
            json.dumps(proof, indent=2) + "\n", encoding="utf8"
        )
    print(
        len(rows),
        "frozen units;",
        sum(len(r["target_ids"]) for r in rows),
        "external target tokens; max input",
        max(len(r["prefix_ids"]) + len(r["target_ids"]) - 1 for r in rows),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("data-dir", "sources", "protocol"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--extract", action="store_true")
    parser.add_argument("--verify-inputs", action="store_true")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--from-task", type=Path)
    parser.add_argument("--reader-python")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--exclude", type=Path, action="append", default=[])
    args = parser.parse_args(argv)
    protocol = json.loads(args.protocol.read_text(encoding="utf8"))
    sources = json.loads(args.sources.read_text(encoding="utf8"))
    if args.extract:
        excluded = [
            row for path in args.exclude for row in json.loads(path.read_text(encoding="utf8"))
        ]
        print(json.dumps(extract(args.data_dir, sources, protocol, excluded), ensure_ascii=False))
    else:
        if not all((args.out, args.from_task, args.reader_python, args.model)):
            parser.error("supply the destination, frozen parent task, parquet reader and model")
        prepare(args, protocol, sources)


if __name__ == "__main__":
    main()
