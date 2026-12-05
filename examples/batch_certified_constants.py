"""Batch certified-constants table builder.

The plane-family structural theorem collapses region decomposition for this specimen class
from 4D adaptive subdivision to 1D root isolation: every active boundary is a plane
k1 = const. This runner mechanizes the per-sequence pipeline:

  scan (float, P3 — proposes only): find every margin crossing zero inside [0,1]
    -> certify (affine + IVT, P1 — disposes): isolate each crossing as a certified constant
    -> table row: sequence, planes with brackets, constant-vs-active margin counts

The output is leveled evidence: the scan is hypothesis generation, the certificates are the
table. Rows are written incrementally (certified-constants.jsonl) so a long batch is
resumable — rerun skips sequences already certified.
"""

from __future__ import annotations

import json
import os
import sys
from fractions import Fraction
from multiprocessing import get_context
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from examples.exact_graph import (Capture, capture_symbolic, dag_support, evaluate_float,
                                  isolate_plane_root_hybrid, margin_support_analysis)

def _atlas_work() -> Path:
    value = os.environ.get("ATLAS_WORK")
    if not value:
        raise RuntimeError("ATLAS_WORK must point at the workspace artifact directory")
    return Path(value)

WORK = _atlas_work()

PANEL = [
    [3, 11, 5, 29], [5, 2, 9, 7], [17, 1, 23, 4], [0, 1, 2, 3],
    [0, 0, 0, 0], [15, 15, 15, 15], [1, 2, 4, 8], [31, 30, 29, 28],
]
SHADOW = [Fraction(1, 3), Fraction(1, 7), Fraction(5, 11), Fraction(2, 5)]
ARTIFACT = str(WORK / "graded-architectures-20261125" / "models" / "graded.artifact")
OUT = WORK / "panopticon-20261125" / "certified-constants.jsonl"


def scan_crossings(cap, tokens, shadow):
    """P3 float scan: which (decision, pair) margins change sign over k1 in [0,1]?
    Proposes brackets for certification — convicts nothing."""
    trace, knobs = capture_symbolic(cap, tokens, shadow)
    others = {f"k{i}": float(shadow[i]) for i in (0, 2, 3)}
    crossings = []
    for d in range(12):
        logits = trace[d]
        chosen = max(range(len(logits)), key=lambda i: logits[i].value)
        for rival in range(4):
            if rival == chosen:
                continue
            diff = cap.dag.sub(logits[chosen].node, logits[rival].node)
            if dag_support(cap.dag, diff) != {"k1"}:
                continue
            vals = []
            for k1v in (0.0, 1.0):
                bindings = dict(others)
                bindings["k1"] = k1v
                vals.append(evaluate_float(cap.dag, diff, bindings, {}))
            if vals[0] * vals[1] < 0:
                crossings.append({"decision": d, "pair": [chosen, rival],
                                  "signs": [float(vals[0]), float(vals[1])]})
    return crossings


def certify_sequence(cap, tokens, shadow):
    """One table row: every scanned crossing certified as a plane constant, or honestly
    marked when isolation fails. The margin support profile rides along as the structural
    invariant check — any deviation from {const, k1} breaks the plane-family theorem."""
    cache = {}
    rows = margin_support_analysis(cap, tokens, shadow)
    const_margins = sum(1 for r in rows if not r["support"])
    univ_margins = sum(1 for r in rows if list(r["support"]) == ["k1"])
    other = [r["support"] for r in rows if r["support"] and list(r["support"]) != ["k1"]]
    crossings = scan_crossings(cap, tokens, shadow)
    planes = []
    for crossing in crossings:
        cert = isolate_plane_root_hybrid(cap, tokens, shadow, crossing["decision"],
                                         tuple(crossing["pair"]), capture_cache=cache)
        if cert["status"] == "isolated":
            lo, hi = cert["root_bracket"]
            planes.append({"decision": crossing["decision"], "pair": crossing["pair"],
                           "bracket": [str(lo), str(hi)], "width": str(hi - lo),
                           "evidence": "P1"})
        else:
            planes.append({"decision": crossing["decision"], "pair": crossing["pair"],
                           "status": cert["status"], "evidence": "P3-only",
                           "semantics": "scan crossing without certification — hypothesis, not constant"})
    return {"tokens": tokens, "planes": planes,
            "margin_profile": {"constant": const_margins, "univariate_k1": univ_margins,
                               "other": len(other)},
            "structure_theorem_holds": not other}


_CAPTURE = None


def _init_capture(artifact):
    global _CAPTURE
    _CAPTURE = Capture(artifact)


def _certify_task(tokens):
    return certify_sequence(_CAPTURE, tokens, SHADOW)


def run_batch(sequences, artifact=ARTIFACT, out=OUT, processes=None):
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            if line.strip():
                done.add(tuple(json.loads(line)["tokens"]))
    todo = [tokens for tokens in sequences if tuple(tokens) not in done]
    if not todo:
        return out
    if processes is None:
        processes = min(len(todo), os.cpu_count() or 1, 8)
    with out.open("a") as handle:
        if processes <= 1:
            capture = Capture(artifact)
            rows = (certify_sequence(capture, tokens, SHADOW) for tokens in todo)
            for tokens, row in zip(todo, rows):
                handle.write(json.dumps(row) + chr(10))
                handle.flush()
                located = sum(1 for p in row["planes"] if "bracket" in p)
                print(f"{tokens}: {located}/{len(row['planes'])} planes certified, "
                      f"profile {row['margin_profile']}, theorem "
                      f"{'HOLDS' if row['structure_theorem_holds'] else 'BROKEN'}", flush=True)
        else:
            with get_context("spawn").Pool(processes, initializer=_init_capture,
                                           initargs=(artifact,)) as pool:
                for tokens, row in zip(todo, pool.imap(_certify_task, todo)):
                    handle.write(json.dumps(row) + chr(10))
                    handle.flush()
                    located = sum(1 for p in row["planes"] if "bracket" in p)
                    print(f"{tokens}: {located}/{len(row['planes'])} planes certified, "
                          f"profile {row['margin_profile']}, theorem "
                          f"{'HOLDS' if row['structure_theorem_holds'] else 'BROKEN'}", flush=True)
    return out


if __name__ == "__main__":
    sequences = [json.loads(line) for line in sys.argv[1:]] or PANEL
    run_batch(sequences)
