"""Reproduce the CPU forward-cache and finite future-query witnesses."""

import argparse
from base64 import b64decode
from hashlib import sha256
from importlib.metadata import version
from itertools import combinations
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


WORKSPACE = Path(__file__).resolve().parents[1]


def _atlas_work() -> Path:
    value = os.environ.get("ATLAS_WORK")
    if not value:
        raise RuntimeError("ATLAS_WORK must point at the workspace artifact directory")
    return Path(value)

WORK = _atlas_work()

QWEN_SNAPSHOT = "060db6499f32faf8b98477b0a26969ef7d8b9987"
TINY_SNAPSHOT = "77f1b168e219585646439073245fe87e56b3023e"
QWEN_MODULE = "model.layers.0.self_attn.q_proj"
TINY_ATTENTION = "transformer.h.0.attn.attention"
TOKENS = [17, 43, 2]
SELECTORS = [{"axis": -2, "index": {"at": -1}}, {"axis": -1, "index": {"range": {"start": 0, "end": 3}}}]


def worker(requests, temp_root):
    env = {**os.environ, "TMP": str(temp_root), "TEMP": str(temp_root), "TMPDIR": str(temp_root),
           "HF_HUB_OFFLINE": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
           "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    process = subprocess.run([sys.executable, "-B", str(WORKSPACE / "python/atlas_worker.py"), "--device", "cpu"],
                             input="\n".join(map(json.dumps, requests)) + "\n", text=True, encoding="utf8",
                             capture_output=True, cwd=WORKSPACE, env=env, timeout=180)
    rows = [json.loads(line) for line in process.stdout.splitlines() if line.strip()]
    if process.returncode or len(rows) != len(requests) or not all("done" in row for row in rows):
        raise RuntimeError({"rows": rows, "stderr": process.stderr})
    receipts = [row["done"] for row in rows]
    for row in receipts:
        assert row["n_forward"] == row["output"]["value"].get("model_forward_calls", 0)
    return receipts


def view(module, **fields):
    return {"module": module, "selectors": SELECTORS, **fields}


def request(model, consumers, **fields):
    return {"op": "forward_observe", "model": "hf:" + str(model), "input_ids": TOKENS,
            "max_retained_bytes": 16, "consumers": consumers, **fields}


def observed(receipt):
    value = receipt["output"]["value"]
    facts = {"n_forward": receipt["n_forward"], "tensor_reads": value["tensor_reads"],
             "hook_registrations": value["hook_registrations"], "cache": value["cache"], "consumers": {}}
    for label, row in value["consumers"].items():
        assert row["status"] == "observed", row
        entry = {key: row[key] for key in ("status", "dtype", "shape", "origin", "summary") if key in row}
        if "bytes" in row:
            raw = b64decode(row["bytes"]["data_base64"])
            digest = "sha256:" + sha256(raw).hexdigest()
            assert digest == row["bytes"]["sha256"]
            entry.update(payload_bytes=len(raw), payload_sha256=digest)
        facts["consumers"][label] = entry
    return facts


def files_bytes(root):
    return sum(path.stat().st_size for path in root.rglob("*") if path.is_file())


def contracts(qwen, tiny, root):
    declaration = {"pure": True, "revision": qwen.name,
                   "scope": "CPU eval, fixed explicit token batch, request-local state",
                   "basis": "Read-only checkpoint with no externally attached state. Paired ordinary CPU output check."}
    qwen_cache = {"root": str(root / "qwen"), "max_bytes": 8192}
    bare = request(qwen, {"query": view(QWEN_MODULE, retain="bytes")}, cache=qwen_cache)
    called = dict(bare, cache={**qwen_cache, "execution_contract": declaration})
    scope_variant = {**declaration, "scope": declaration["scope"] + ", alternate policy namespace"}
    changed = dict(bare, cache={**qwen_cache, "execution_contract": scope_variant})
    stock = request(tiny, {"query": view(TINY_ATTENTION + ".q_proj", retain="bytes")},
                    cache={"root": str(root / "gpt"), "max_bytes": 8192})
    runs = worker([bare, bare, called, stock], root) + worker([called, changed, bare, stock], root)
    receipts = [observed(row) for row in runs]
    assert [row["n_forward"] for row in receipts] == [1, 1, 1, 1, 0, 1, 1, 0]
    assert [row["cache"]["status"] for row in receipts] == [
        "ineligible", "ineligible", "miss", "miss", "hit", "miss", "ineligible", "hit"]
    assert all(receipts[i]["cache"]["execution_contract"]["authority"] == "caller" for i in (2, 4, 5))
    assert all(receipts[i]["cache"]["execution_contract"]["provider"] == "builtin:gpt_neo_cpu" for i in (3, 7))
    digests = [row["consumers"]["query"]["payload_sha256"] for row in receipts]
    assert len({digest for i, digest in enumerate(digests) if i not in (3, 7)}) == 1 and digests[3] == digests[7]
    objects = list((root / "qwen/forward-cache-v1/objects").glob("*/*"))
    assert [path.stat().st_size for path in objects] == [8]
    assert digests[2] == "sha256:" + sha256(objects[0].read_bytes()).hexdigest()
    labels = ["qwen_no_claim", "qwen_no_claim_repeat", "qwen_caller_cold", "tinystories_provider_cold",
              "qwen_caller_hot", "qwen_other_scope", "qwen_claim_removed", "tinystories_provider_hot"]
    return {"model_revisions": {"qwen": qwen.name, "tinystories": tiny.name}, "token_ids": TOKENS,
            "selectors": SELECTORS, "qwen_module": QWEN_MODULE, "tinystories_module": TINY_ATTENTION + ".q_proj",
            "qwen_object_bytes": objects[0].stat().st_size,
            "receipts": [dict(row, scenario=name, process=1 + (i >= 4))
                         for i, (name, row) in enumerate(zip(labels, receipts, strict=True))]}


def exhaustive_frontier(costs, choices, repeats, budget):
    """Independent oracle that enumerates physical record subsets directly."""
    points = set()
    for n in range(len(costs) + 1):
        for selected in map(set, combinations(costs, n)):
            blobs = {digest: size for key in selected for digest, size in costs[key]["blobs"].items()}
            size = sum(blobs.values()) + sum(costs[key]["index_bytes"] for key in selected)
            if size > budget:
                continue
            unpaid = sum(repeats[name] for name, groups in choices.items() if groups is None or any(
                all(set(alternative) - selected for alternative in choices_for_group) for choices_for_group in groups))
            points.add((size, unpaid))
    return sorted(point for point in points if not any(other != point and other[0] <= point[0]
                                                       and other[1] <= point[1] for other in points))


def future_queries(tiny, root):
    q, v = TINY_ATTENTION + ".q_proj", TINY_ATTENTION + ".v_proj"
    source = root / "corpus"
    cache = {"root": str(source), "max_bytes": 8192}
    harvest = request(tiny, {"q": view(q, retain="bytes", summary=["shape"]), "v": view(v, summary=["shape"])},
                      cache=cache)
    cold, = worker([harvest], root)
    workload = [
        ("Q bytes", 2, request(tiny, {"x": view(q, retain="bytes")})),
        ("new Q rank", 1, request(tiny, {"x": view(q, summary=["rank"])})),
        ("V prior shape", 2, request(tiny, {"x": view(v, summary=["shape"])})),
        ("unseen input", 3, request(tiny, {"x": view(q, retain="bytes")}, input_ids=[17, 43, 3])),
    ]
    queries = [dict(id=name, repeats=count, request=query) for name, count, query in workload]
    seed = root / "seed"
    plan, = worker([{"op": "forward_cache_plan", "cache": cache, "seed_root": str(seed), "queries": queries,
                     "max_bytes": 3000, "max_states": 4096}], root)
    report = plan["output"]["value"]
    oracle = exhaustive_frontier(report["record_costs"], report["query_choices"], report["query_repeats"], 3000)
    assert report["frontier_complete"]
    assert oracle == sorted((row["retained_bytes"], row["predicted_forward_calls"]) for row in report["frontier"])
    before = files_bytes(seed)
    replay = worker([dict(query, cache=report["seeded_cache"]) for _, count, query in workload for _ in range(count)], root)
    actual = [observed(row) for row in replay]
    assert [row["n_forward"] for row in actual] == [0, 0, 0, 0, 0, 1, 1, 1]
    assert all(row["cache"]["writes"] == 0 for row in actual)
    assert before == files_bytes(seed) == report["selected"]["retained_bytes"]
    assert actual[2]["consumers"]["x"]["summary"]["rank"]["origin"] == "retained"
    assert actual[3]["consumers"]["x"]["summary"]["shape"]["origin"] == "cache"
    del report["seeded_cache"]["root"]
    portable = [{"id": name, "repeats": count, "request": {k: v for k, v in query.items() if k != "model"}}
                for name, count, query in workload]
    return {"model_revision": tiny.name, "source_file_bytes": files_bytes(source), "source_receipt": observed(cold),
            "source_request": {k: v for k, v in harvest.items() if k not in ("model", "cache")},
            "queries": portable, "plan_n_forward": plan["n_forward"], "plan": report,
            "independent_subsets": 2 ** len(report["record_costs"]), "independent_frontier": oracle,
            "replay_receipts": actual, "seed_bytes_before_and_after": [before, files_bytes(seed)]}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--qwen", type=Path, default=WORK / "models" / "Qwen2.5-0.5B" / QWEN_SNAPSHOT)
    cli.add_argument("--tinystories", type=Path, default=WORK / "models" / "TinyStories-1M" / TINY_SNAPSHOT)
    cli.add_argument("--temp-root", required=True, type=Path)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    base = args.temp_root.resolve(strict=True)
    environment = {"python": sys.version.split()[0], "torch": version("torch"),
                   "transformers": version("transformers"), "device": "cpu", "cpu_threads": 1}
    with TemporaryDirectory(dir=base, prefix="atlas-forward-cache-evidence-") as temp:
        root = Path(temp)
        assert root.resolve().parent == base
        result = {"schema": "atlas.forward_observation_cache_evidence/1", "environment": environment,
                  "receipt_source": "python/atlas_worker.py --device cpu, one NDJSON request per line, done receipts",
                  "reproduction": ["python", "-B", "examples/verify_forward_observation_cache.py", "--temp-root", "<existing scratch directory>"],
                  "scope": "local checkpoints at the recorded revisions, measured serialized file lengths, fixed read-only future replay",
                  "contracts": contracts(args.qwen.resolve(strict=True), args.tinystories.resolve(strict=True), root),
                  "future_queries": future_queries(args.tinystories.resolve(strict=True), root)}
    payload = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    if args.out is None:
        print(payload, end="")
    else:
        args.out.write_text(payload, encoding="utf-8")


if __name__ == "__main__":
    main()
