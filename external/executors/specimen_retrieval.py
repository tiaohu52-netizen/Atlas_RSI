"""User-run, stdlib-only trainer for a synthetic two-weight network (not a Transformer).

The causal KV branch is fixed last-write memory. The shortcut sees only the terminal
hint. Only their two readout gains learn. Labels come from a separate task interpreter.
One mean gradient step of 1/2 (score - label)^2 per checkpoint; examples_seen counts
actual presentations in THAT step, not the ancestry, pool size, or developer probes.
No Atlas import, worker, subprocess, model download, implicit fit or sealed-set tuning.
--prepare-probe emits only an invocation on the frozen parent. After a separate catalog
call, --feedback takes its operation result. Without either flag, retain the original
local selection experiment. No flag implicitly starts an Atlas process.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random
import struct
import sys


def task_value(row):
    """Task interpreter: apply all writes in order, then read the addressed register."""
    memory = dict(zip(row["keys"], row["values"], strict=True))
    return memory[row["query"]]


def features(row, hint_scale, *, mask_kv=False, mask_hint=False):
    # Fixed binary match gate: a matching token overwrites this scalar activation.
    # No lookup in the task interpreter or the checkpoint/training manifest.
    mem = 0.0
    if not mask_kv:
        for key, value in zip(row["keys"], row["values"], strict=True):
            if key == row["query"]:
                mem = float(value)
    cue = 0.0 if mask_hint else hint_scale * row["hint"]
    return mem, cue


def forward(weights, row, hint_scale, **mask):
    x, h = features(row, hint_scale, **mask)
    return weights[0] * x + weights[1] * h


def decision(score):
    """Binary signs; exact zero is a tie/miss for this binary task."""
    return int(score > 0) - int(score < 0)


def checkpoint(weights, scale, parent_id, seen):
    # State, not a generation label. Both languages hash the same three IEEE-754 BE words.
    data = b"last-write-kv/v1\0" + struct.pack(">ddd", scale, *weights)
    return {"weights": list(weights), "state_id": "sha256:" + hashlib.sha256(data).hexdigest(),
            "parent_state_id": parent_id, "examples_seen": seen}


def batch_step(parent, examples, rate, scale):
    """Fit a NEW pair of weights. No early stopping, repeated epochs, or best-child choice."""
    wk, wh = parent["weights"]
    gk = gh = 0.0
    seen = 0
    for row in examples:
        x, h = features(row, scale)
        residual = wk * x + wh * h - task_value(row)
        gk += residual * x
        gh += residual * h
        seen += 1
    if not seen:
        raise ValueError("empty training batch")
    return checkpoint([wk - rate * (gk / seen), wh - rate * (gh / seen)], scale,
                      parent["state_id"], seen)


def select_batch(pool, count, development=None, scores=None):
    """Stable FIFO, or first take rows in strata the *frozen parent actually missed*.

    Stratum = whether terminal hint disagrees with the task. For a missed stratum use
    NEW rows from the common training pool, not the failed probes. No candidate model
    forwards. With no informative feedback retain the unaltered FIFO ordering.
    """
    if not 0 < count <= len(pool):
        raise ValueError("batch must fit the candidate pool")
    order = list(range(len(pool)))
    if development is not None or scores is not None:
        if development is None or scores is None:
            raise ValueError("development examples and measured scores must be paired")
        missed = set()
        for row, score in zip(development, scores, strict=True):
            y = task_value(row)
            if decision(score) != y:
                missed.add(y != row["hint"])
        if missed:
            order.sort(key=lambda i: (task_value(pool[i]) != pool[i]["hint"]) not in missed)
    return order[:count]


def _row(rng, domain, answer, repeat, conflict):
    query, key_b, key_c = rng.sample(domain, 3)
    keys = [query, key_b, key_c, query if repeat else key_b]
    rng.shuffle(keys)
    values = [rng.choice((-1, 1)) for _ in keys]
    matches = [i for i, k in enumerate(keys) if k == query]
    values[matches[0]] = -answer  # stale on an overwritten key, not the task answer
    values[matches[-1]] = answer
    return {"keys": keys, "values": values, "query": query, "hint": -answer if conflict else answer}


PROBE = "atlas.retrieval_probe_request/1"
PROPOSAL = "atlas.retrieval_selection_proposal/1"
OPERATION = "recursion.retrieval_feedback"
PROVENANCE = "external/executors/specimen_retrieval.py; synthetic last-write-kv/v1; CPU binary64"


def _prepare(seed, batch_examples):
    if not 0 <= seed < 2**64 or batch_examples < 1:
        raise ValueError("need an unsigned 64-bit seed and a positive batch size")
    rng = random.Random(seed)
    # Split by actual key identity (including distractors), not by a split-name string.
    keys = rng.sample(range(2**30), 12)
    warm_keys, dev_keys, pool_keys, held_keys = [keys[i:i + 3] for i in range(0, 12, 3)]
    scale, parent_rate = 2.0, 1/8
    warmup = [_row(rng, warm_keys, (-1)**i, bool(i % 2), False) for i in range(4)]
    development = [_row(rng, dev_keys, y, repeat, conflict)
                   for y, repeat, conflict in [(-1, False, False), (1, True, False),
                                              (-1, True, True), (1, False, True)]]
    # Preregistered supply order: an ordinary cue-aligned block, then a cue-conflict block.
    # Never present this order as a random baseline or as equal total selection cost.
    candidates = [_row(rng, pool_keys, (-1)**i, bool(i % 2), conflict)
                  for conflict in (False, True) for i in range(batch_examples)]
    initial = checkpoint([0.0, 0.0], scale, None, 0)
    parent = batch_step(initial, warmup, parent_rate, scale)
    request = {"schema": PROBE, "parent_weights": parent["weights"], "parent_state_id": parent["state_id"],
               "hint_scale": scale, "development": development, "candidates": candidates,
               "batch_examples": batch_examples, "provenance": PROVENANCE}
    # Keep the continuation private. Neither held-out rows/keys nor an RNG seed is an input port.
    return request, (initial, parent, warmup, parent_rate, rng, held_keys)


def prepare_probe(seed=17, batch_examples=4):
    req, _ = _prepare(seed, batch_examples)
    return {"operation": OPERATION, "inputs": {"request": {"kind": "inline", "value": {"schema": PROBE, "value": req}}}}


def _wire(value):
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False, allow_nan=False, sort_keys=True)


def _digest(value):
    return "sha256:" + hashlib.sha256(_wire(value).encode("utf-8")).hexdigest()


def _bits(value):
    return int.from_bytes(struct.pack(">d", value), "big")


def _request_digest(req):
    def words(rows):
        return [[p["keys"], p["values"], p["query"], p["hint"]] for p in rows]
    return _digest([req["schema"], req["parent_state_id"], _bits(req["hint_scale"]),
                    list(map(_bits, req["parent_weights"])), words(req["development"]),
                    words(req["candidates"]), req["batch_examples"], req["provenance"]])


def _require(ok, why):
    if not ok:
        raise ValueError("invalid retrieval feedback: " + why)


def _consume_feedback(result, req):
    """Validate the offered certificate; always return the offered indices, never re-select.

    The SHA-256s bind contents, not the identity of an issuer. Even a rehashed incorrect
    proposal is rejected using the locally reconstructed experiment and the frozen model.
    """
    _require(isinstance(result, dict) and result.get("schema") == "atlas.operation_result/1"
             and result.get("operation") == OPERATION and result.get("status") == "ready", "not the ready catalog operation")
    out = result.get("output")
    _require(isinstance(out, dict) and out.get("schema") == PROPOSAL, "wrong output port schema")
    p = out.get("value")
    fields = {"schema", "authority", "request", "request_digest", "parent_state_id", "observations", "indices", "work", "proposal_digest"}
    _require(isinstance(p, dict) and set(p) == fields and p["schema"] == PROPOSAL and p["authority"] == "proposal", "not a read-only proposal")
    # JSON comparison also distinguishes boolean true from integer 1, and rejects NaN/Inf.
    _require(_wire(p["request"]) == _wire(req) and p["request_digest"] == _request_digest(req)
             and p["parent_state_id"] == req["parent_state_id"], "different parent, problem, budget or provenance")
    dev, pool, n = req["development"], req["candidates"], req["batch_examples"]
    _require(isinstance(p["observations"], list) and len(p["observations"]) == len(dev), "development count")
    work = {"parent_forwards": len(dev), "candidates_examined": len(pool), "proposed_examples": n}
    _require(_wire(p["work"]) == _wire(work), "work accounting")
    words, missed, scores = [], set(), []
    for i, (e, row) in enumerate(zip(dev, p["observations"], strict=True)):
        score = forward(req["parent_weights"], e, req["hint_scale"])
        y, d = task_value(e), decision(score)
        conflict, wrong = y != e["hint"], d != y
        expected = dict(index=i, task_value=y, score=score, decision=d, conflict=conflict, missed=wrong)
        _require(_wire(row) == _wire(expected), "frozen development observation")
        words.append([i, y, _bits(score), d, conflict, wrong])
        scores.append(row["score"])
        if wrong:
            missed.add(conflict)
    ids = p["indices"]
    _require(isinstance(ids, list) and len(ids) == n and all(type(i) is int and 0 <= i < len(pool) for i in ids)
             and len(set(ids)) == n, "index count, type, range or uniqueness")
    # Certificate of the stable top prefix: offered ranks increase and NO omitted item
    # precedes the last offered rank. This checks the offer; it never generates a batch.
    ranks = [((task_value(e) != e["hint"]) not in missed, i) for i, e in enumerate(pool)]
    offered = set(ids)
    _require(all(ranks[a] < ranks[b] for a, b in zip(ids, ids[1:]))
             and all(rank > ranks[ids[-1]] for i, rank in enumerate(ranks) if i not in offered), "selection is not the stable failure prefix")
    expected_digest = _digest([PROPOSAL, "proposal", p["request_digest"], req["parent_state_id"], words,
                               ids, [len(dev), len(pool), n]])
    _require(p["proposal_digest"] == expected_digest, "proposal digest")
    return ids, scores, p["proposal_digest"]


_LOCAL_ONLY = object()


def make_case(seed=17, batch_examples=4, *, feedback=_LOCAL_ONLY):
    request, (initial, parent, warmup, parent_rate, rng, held_keys) = _prepare(seed, batch_examples)
    scale, development, candidates = request["hint_scale"], request["development"], request["candidates"]
    update_rate = 1/16
    # This arm has no feedback port; the same parent, FIFO indices, and budget in both modes.
    blind = select_batch(candidates, batch_examples)
    receipt = {}
    if feedback is _LOCAL_ONLY:  # original local-only experiment; explicit null is invalid
        dev_scores = [forward(parent["weights"], row, scale) for row in development]
        informed = select_batch(candidates, batch_examples, development, dev_scores)
    else:
        informed, dev_scores, receipt["proposal_digest"] = _consume_feedback(feedback, request)
    without_feedback = batch_step(parent, (candidates[i] for i in blind), update_rate, scale)
    with_feedback = batch_step(parent, (candidates[i] for i in informed), update_rate, scale)

    # Only now materialize paired tests. Each mapping/query is presented with BOTH hints.
    held_out = []
    for repeat in (True, False):
        for y in (-1, 1):
            aligned = _row(rng, held_keys, y, repeat, False)
            held_out.extend([aligned, dict(aligned, hint=-y)])
    return {"hint_scale": scale, "initial": initial, "parent": parent,
            "without_feedback": without_feedback, "with_feedback": with_feedback,
            "training": {
                **receipt, "provenance": PROVENANCE,
                "seed": seed, "optimizer": "one-mean-gradient-step/half-squared-error-v1",
                "parent_rate": parent_rate, "update_rate": update_rate, "batch_examples": batch_examples,
                "warmup": warmup, "development": development, "parent_dev_scores": dev_scores,
                "candidates": candidates, "without_feedback_indices": blind, "with_feedback_indices": informed,
            }, "held_out": held_out, "probe_index": 1}


def _unique_fields(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON key in feedback")
    return obj


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--batch-examples", type=int, default=4, help="one update of this many rows PER sibling")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-probe", action="store_true", help="emit a catalog Invocation; no child training or final evaluation")
    mode.add_argument("--feedback", type=Path, help="explicitly train from a ready recursion.retrieval_feedback OperationResult")
    parser.add_argument("--out", required=True, help="write JSON here (or - for stdout)")
    args = parser.parse_args()
    try:
        if args.prepare_probe:
            value = prepare_probe(args.seed, args.batch_examples)
        elif args.feedback is not None:
            result = json.loads(args.feedback.read_text(encoding="utf-8-sig"), object_pairs_hook=_unique_fields)
            value = make_case(args.seed, args.batch_examples, feedback=result)
        else:
            value = make_case(args.seed, args.batch_examples)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    text = json.dumps(value, indent=2, allow_nan=False) + "\n"
    if args.out == "-":
        sys.stdout.write(text)
    else:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
