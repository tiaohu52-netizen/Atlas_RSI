"""Train a compute-allocation readout from measured answers and native RSI feedback."""

from __future__ import annotations

from contextlib import contextmanager
import json
import math
import os
import subprocess

import numpy as np
from . import ir_doc
from .cooperative_lineage import digest
from .contract.generated import schema_id


@contextmanager
def calculators():
    from .ir_eval import ATLAS_BIN

    proc = subprocess.Popen(
        [os.environ.get("ATLAS_BIN") or ATLAS_BIN, "component", "invoke", "--stream"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf8",
    )

    def invoke(op, **inputs):
        typed = {
            port: {"kind": "inline", "value": {"schema": v["schema"], "value": v}}
            for port, v in inputs.items()
        }
        proc.stdin.write(json.dumps({"operation": op, "inputs": typed}, allow_nan=False) + "\n")
        proc.stdin.flush()
        row = json.loads(proc.stdout.readline())
        if row.get("operation") != op or row.get("status") != "ready":
            raise ValueError(f"{op}: {row.get('issues') or row.get('status')}")
        return row["output"]["value"]

    try:
        yield invoke
    finally:
        proc.stdin.close()
        proc.wait()
        proc.stdout.close()


def features(invoke, matrix, length, formulas):
    matrix = np.asarray(matrix, dtype=float)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError("invalid paired, pooled loop-boundary measurement")
    values = [float(np.log1p(length)), float(np.trace(matrix) / len(matrix))]
    if formulas:
        doc = ir_doc.Document("loop-observation", local_formulas=[f["source"] for f in formulas])
        doc.add_input(ir_doc.input_value("x", matrix.tolist()))
        for i, f in enumerate(formulas):
            name = f"f{i}"
            doc.add_node(ir_doc.node(name, f["name"], [("x", "x")]))
            doc.add_output(ir_doc.output_value(name, name, "loop_boundary_measurement"))
        measured = invoke("compute.evaluate", computation=doc.build())
        values.extend(float(ir_doc.read_output(measured, f"f{i}")) for i in range(len(formulas)))
    if not np.isfinite(values).all():
        raise ValueError("undefined candidate formula on real model input")
    return np.array(values)


def normalize(x, spec):
    return np.append((x - np.array(spec["center"])) / np.array(spec["spread"]), 1.0)


def desired(row, counts):
    feasible = [i for i, n in enumerate(counts) if row["arms"][str(n)]["correct"]]
    return min(feasible) if feasible else None


def quality(rows, choices, counts):
    correct = losses = visits = 0
    for row, choice in zip(rows, choices):
        n = counts[int(choice)]
        a = row["arms"][str(n)]
        correct += a["correct"]
        losses += row["arms"][str(counts[-1])]["correct"] and not a["correct"]
        # Compare repeat visits on matched prompts. End-to-end timing is measured separately on audit.
        visits += n * (row["prompt_length"] + len(a["tokens"]) - 1)
    return {
        "correct": int(correct),
        "new_failures": int(losses),
        "repeat_token_visits": int(visits),
    }


def merit(row):
    return row["correct"], -row["new_failures"], -row["repeat_token_visits"]


def train(invoke, observations, formulas, rounds, loss_band, receipts=None):
    counts, rows = observations["counts"], observations["rows"]
    if len(counts) < 2 or counts != sorted(set(counts)):
        raise ValueError("need two or more distinct ordered execution budgets")
    fit = [r for r in rows if r["split"] == "fit" and desired(r, counts) is not None]
    val = [r for r in rows if r["split"] == "validation"]
    if not val or len(fit) < 2 or any(r["split"] not in ("fit", "validation") for r in rows):
        raise ValueError("independent validation and answered development examples are required")
    raw = np.stack(
        [
            features(invoke, r["arms"][str(counts[0])]["matrix"], r["prompt_length"], formulas)
            for r in [*fit, *val]
        ]
    )
    center, spread = raw[: len(fit)].mean(0), raw[: len(fit)].std(0)
    shape = {"center": center.tolist(), "spread": np.where(spread > 1e-10, spread, 1.0).tolist()}
    x = np.stack([normalize(z, shape) for z in raw])
    frame = digest(
        {"source": observations["identity"], "features": formulas, "scale": shape, "counts": counts}
    )
    w = np.zeros((len(counts), x.shape[1]), dtype=np.float32)
    w[-1, -1] = 1
    original = x[: len(fit)] @ w.T

    def checkpoint(w):
        return digest([frame, w.tolist()])

    def measure(w):
        return quality(val, (x[len(fit) :] @ w.T).argmax(1), counts)

    best = {"kind": "static", "count": counts[-1], "validation": measure(w)}
    learned = None
    for i, n in enumerate(counts):
        q = quality(val, [i] * len(val), counts)
        if merit(q) > merit(best["validation"]):
            best = {"kind": "static", "count": n, "validation": q}
    y = np.array([desired(r, counts) for r in fit])
    source = observations["cases_digest"]
    reference = checkpoint(w)
    tried = set()
    history = []
    follow = None
    for i in range(rounds):
        logits = x[: len(fit)] @ w.T
        before = checkpoint(w)
        if follow is None:
            nll = np.logaddexp.reduce(logits, axis=1) - logits[np.arange(len(y)), y]
            ordered = sorted(
                (j for j in range(len(y)) if j not in tried), key=lambda j: (-nll[j], fit[j]["id"])
            )
            if not ordered:
                break
            target = ordered[0]
            tried.add(target)

            def probe(j):
                return {
                    "id": fit[j]["id"],
                    "logits": logits[j].tolist(),
                    "features": x[j].tolist(),
                    "answer": int(y[j]),
                }

            request = {
                "schema": schema_id("readout_step_request"),
                "run_id": frame,
                "frame": frame,
                "checkpoint": before,
                "reference_checkpoint": reference,
                "split": "dev",
                "target": probe(target),
                "anchors": [
                    {
                        "probe": probe(j),
                        "reference_logits": original[j].tolist(),
                        "loss_limit": loss_band,
                    }
                    for j in range(len(y))
                    if j != target
                ],
                "preserve_rows": [],
                "fixed_anchors": [],
                "direction": None,
                "caliber": {
                    "max_step": 1.0,
                    "max_bisections": 16,
                    "rate": 1.0,
                    "relative_cutoff": 1e-8,
                    "logit_tolerance": 2e-5,
                    "loss_error_bound": 1e-7,
                },
                "provenance": source,
            }
            proposal = invoke("recursion.readout_step", request=request)
            origin = "measured_fit_error"
        else:
            proposal, follow = follow, None
            origin = "recursion.dynamic_feedback"
        if proposal["request"]["checkpoint"] != before:
            raise ValueError("proposal belongs to a different readout checkpoint")
        result = proposal["value"]
        entry = {
            "round": i + 1,
            "origin": origin,
            "parent": before,
            "target": proposal["request"]["target"]["id"],
            "proposal": proposal["proposal_digest"],
            "proposal_status": result["status"],
            "step": result["step"],
        }
        history.append(entry)
        if result["step"] is None or result["step"] <= 0:
            if receipts is not None:
                receipts.append(proposal)
            continue
        child = (w.astype(float) + result["step"] * np.asarray(result["direction"])).astype(
            np.float32
        )
        after = checkpoint(child)
        if before == after:
            entry["status"] = "unchanged_readout"
            if receipts is not None:
                receipts.append(proposal)
            continue
        observed = x[: len(fit)] @ child.T
        reply = {
            "schema": schema_id("dynamic_feedback_request"),
            "proposal_digest": proposal["proposal_digest"],
            "frame": frame,
            "parent_checkpoint": before,
            "child_checkpoint": after,
            "applied_step": result["step"],
            "readings": [{"id": r["id"], "logits": row.tolist()} for r, row in zip(fit, observed)],
            "additional_anchor_budget": 1,
            "provenance": digest([source, after, observed.tolist()]),
        }
        feedback = invoke("recursion.dynamic_feedback", proposal=proposal, request=reply)
        if receipts is not None:
            receipts.append(feedback)
        decision = feedback["value"]
        entry.update(
            status=decision["status"],
            child=after,
            feedback=feedback["report_digest"],
            added_anchors=decision["added_anchors"],
            observed_gain=decision["observed_gain_nats"],
        )
        if decision["status"] != "consistent_with_forecast":
            continue
        w, follow = child, decision["next"]
        entry["validation"] = q = measure(w)
        candidate = {
            "kind": "readout",
            "weights": w.tolist(),
            "scale": shape,
            "formulas": formulas,
            "checkpoint": after,
            "frame": frame,
            "validation": q,
        }
        if learned is None or merit(q) > merit(learned["validation"]):
            learned = candidate
        if merit(q) > merit(best["validation"]):
            best = candidate
    return {
        "selected": best,
        "best_measured_readout": learned,
        "rounds": history,
        "frame": frame,
        "labeled_fit_cases": len(fit),
        "validation_cases": len(val),
        "formula_names": [f["name"] for f in formulas],
    }


def fit_policy(obs, jump, rounds, band, receipts=None):
    if (
        obs.get("schema") != schema_id("loop_capture")
        or jump.get("schema") != schema_id("rsi_jump")
        or type(rounds) is not int
        or rounds < 1
        or not math.isfinite(band)
        or band < 0
    ):
        raise ValueError("invalid typed RSI inputs or iteration budget")
    inventory = {v["name"]: v for v in jump["discovery"]["discovered"]}
    formulas = [
        {"name": n, "source": inventory[n]["source"], "body_digest": inventory[n]["body_digest"]}
        for n in jump["new_programs"]
    ]
    with calculators() as invoke:
        baseline = train(invoke, obs, [], rounds, band, receipts)
        expanded = train(invoke, obs, formulas, rounds, band, receipts) if formulas else baseline
    policy = {
        "schema": schema_id("loop_policy"),
        "counts": obs["counts"],
        "identity": obs["identity"],
        "development_digest": obs["cases_digest"],
        "development_ids": [r["id"] for r in obs["rows"]],
        "development_prompts": [r["prompt_digest"] for r in obs["rows"]],
        "jump_digest": jump["jump_digest"],
        "jump_programs": formulas,
        "builtin": baseline,
        "expanded": expanded,
        "decision": "frozen_before_audit",
    }
    policy["digest"] = digest(policy)
    return policy
