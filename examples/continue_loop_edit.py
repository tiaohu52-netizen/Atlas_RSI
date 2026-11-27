"""Prepare a new Atlas research request from an accepted child and unused source windows.

The pool is a JSON list of {id, group, document_sha256, character_offset, text} documents.
All splits are by source file. The previous sealed panel becomes known protection data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def select(pool, excluded, *, seed, rounds, sizes, lengths):
    if rounds < 1 or len(sizes) != 4 or min(sizes) < 1 or not lengths or min(lengths) < 1:
        raise ValueError("positive round, panel and token budgets required")
    fit, val, gate, audit = sizes
    plan = (
        ["fit"] * fit
        + ["validation"] * val
        + [f"gate-{i}" for i in range(1, rounds + 1) for _ in range(gate)]
        + ["audit"] * audit
    )
    ids = {a["id"] for a in excluded}
    hashes = {a["document_sha256"] for a in excluded}
    groups = {}
    for doc in sorted(pool, key=lambda d: (d["id"], d["document_sha256"])):
        name, fingerprint = doc["id"], doc["document_sha256"]
        if name in ids or fingerprint in hashes:
            continue
        if (
            not name.strip()
            or not doc["text"].strip()
            or not doc["group"].strip()
            or len(fingerprint) != 64
        ):
            raise ValueError("invalid source identity or content")
        ids.add(name)
        hashes.add(fingerprint)
        order = hashlib.sha256((seed + "|" + name).encode()).hexdigest()
        groups.setdefault(doc["group"], []).append((order, doc))
    if not groups:
        raise ValueError("no unused source files available")
    result = []
    for group, entries in sorted(groups.items()):
        if len(entries) < len(plan):
            raise ValueError(f"{group} needs {len(plan)} distinct new files; found {len(entries)}")
        for index, ((_, doc), split) in enumerate(zip(sorted(entries), plan)):
            result.append({**doc, "split": split, "input_tokens": lengths[index % len(lengths)]})
    return result


def transfer_decision(study, report, request, footprint):
    """Bind an outside transfer decision to the same model versions and actual source windows."""
    matches = [
        s["request"]["study"]
        for s in request["steps"]
        if (s.get("request") or {}).get("op") == "loop_footprint"
    ]
    if len(matches) != 1 or report["status"] != "eligible":
        raise ValueError("transfer requires one footprint task for a terminal-eligible candidate")
    declared = matches[0]
    start = study["campaign"]["initial_model_digest"]
    final = report["campaign"]["child_digest"]
    if (
        declared["seed"]["digest"] != start
        or footprint["seed_digest"] != start
        or declared["child"]["digest"] != final
        or footprint["child_digest"] != final
        or declared["child"]["patch"]["id"] != report["patch"]["id"]
        or footprint["root_digest"] != report["base_digest"]
    ):
        raise ValueError("transfer refers to different weights")
    cases = declared["contexts"]

    def identity(row):
        return tuple(
            row[k] for k in ("id", "group", "document_sha256", "character_offset", "split")
        ) + (row.get("input_tokens", declared["input_tokens"]),)

    if [identity(row) for row in cases] != [identity(row) for row in footprint["contexts"]]:
        raise ValueError("transfer report and request have different windows")
    previous = {c["document_sha256"] for c in study["contexts"]}
    if any(c["split"] != "audit" or c["document_sha256"] in previous for c in cases):
        raise ValueError("transfer must be an independent audit")
    policy = footprint["decision"]["policy"]
    if (
        declared["min_gap_reduction"] != study["min_gap_reduction"]
        or policy["min_gain"] != study["min_gap_reduction"]
        or declared["max_final_drift"] != study["max_final_drift"]
        or any(
            policy[k] != study["max_final_drift"]
            for k in ("max_case_regression", "max_group_regression", "max_global_regression")
        )
    ):
        raise ValueError("transfer used different acceptance limits")
    selected = footprint["decision"]["selected"]
    if selected not in (None, "frozen"):
        raise ValueError("transfer must judge exactly the frozen child")
    return selected == "frozen", [
        dict(row, split="guard", input_tokens=row.get("input_tokens", declared["input_tokens"]))
        for row in cases
    ]


def continuation(prior_request, report, fresh, *, id, max_regions, ancestors=(), transfer=None):
    study = prior_request["internal"]
    if report["base_digest"] != report["final_model_digest"] or report.get("status") not in (
        "eligible",
        "no_candidate",
        "audit_rejected",
    ):
        raise ValueError("prior research did not reach a verified boundary")
    result = report.get("campaign") or {}
    if result.get("study_digest"):
        from atlas_runtime.cooperative_lineage import digest

        if result["study_digest"] != digest(study):
            raise ValueError("prior report and research request do not match")
    advance, extra_guard = report["status"] == "eligible", []
    if transfer is not None:
        advance, extra_guard = transfer_decision(study, report, *transfer)
    if advance:
        patch = report["patch"]
        start = result.get("child_digest")
    else:
        patch = study["campaign"]["initial_patch"]
        start = result.get("start_digest")
        if (
            result.get("start_patch_id") != patch["id"]
            or start != study["campaign"]["initial_model_digest"]
        ):
            raise ValueError("no verified incumbent is available after the veto")
    if (
        not start
        or patch["parent_chain"] != report["base_digest"]
        or patch["base_model_digest"] != report["base_digest"]
    ):
        raise ValueError(
            "continuation requires a verified child digest and cumulative original-relative patch"
        )
    previous = [
        *study.get("campaign", {}).get("history", []),
        *ancestors,
        *study["contexts"],
        *extra_guard,
    ]
    old_ids = {c["id"] for c in previous}
    old_hashes = {c["document_sha256"] for c in previous}
    history = sorted({(c["id"], c["document_sha256"]) for c in previous})
    if any(c["id"] in old_ids or c["document_sha256"] in old_hashes for c in fresh):
        raise ValueError("a fresh cohort reuses an earlier source")
    gates = {c["split"] for c in fresh if c["split"].startswith("gate-")}
    if (
        not gates
        or gates != {f"gate-{i + 1}" for i in range(len(gates))}
        or {c["split"] for c in fresh} != {"fit", "validation", "audit", *gates}
    ):
        raise ValueError(
            "fresh contexts must include fitting, validation, each round gate and a terminal audit"
        )
    opened = {"guard", "validation"}
    if report.get("audit") is not None:
        opened.add("audit")
    opened.update(f"gate-{r['round']}" for r in report.get("rounds", []) if "gate" in r)
    guards = [
        dict(c, split="guard", input_tokens=c.get("input_tokens", study["input_tokens"]))
        for c in study["contexts"]
        if c["split"] in opened
    ]
    guards.extend(extra_guard)
    campaign = {
        **{k: v for k, v in study["campaign"].items() if k != "recalibrate"},
        "initial_patch": patch,
        "initial_model_digest": start,
        "max_regions": max_regions,
        "adaptive_calibration": True,
        "history": [{"id": name, "document_sha256": h} for name, h in history],
    }
    return {
        "id": id,
        "goal": prior_request["goal"],
        "budget": 1,
        "internal": {
            **study,
            "rounds": len(gates),
            "input_tokens": max(
                study["input_tokens"], max(c["input_tokens"] for c in [*fresh, *guards])
            ),
            "contexts": fresh + guards,
            "campaign": campaign,
        },
    }


def main():
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("prior-request", "report", "pool", "id", "out"):
        p.add_argument("--" + arg, required=True)
    p.add_argument("--ancestor-request", action="append", default=[])
    p.add_argument("--transfer-request")
    p.add_argument("--transfer-report")
    p.add_argument("--rounds", type=int, default=4)
    p.add_argument("--max-regions", type=int, required=True)
    p.add_argument(
        "--sizes",
        type=int,
        nargs=4,
        default=[4, 3, 3, 16],
        metavar=("FIT", "VAL", "GATE", "AUDIT"),
    )
    p.add_argument("--lengths", type=int, nargs="+", default=[64, 128, 192, 256])
    args = p.parse_args()
    read = lambda n: json.loads(Path(n).read_text(encoding="utf8"))
    prior = read(args.prior_request)
    study = prior["internal"]
    report = read(args.report)
    if bool(args.transfer_request) != bool(args.transfer_report):
        p.error("supply both the footprint task and its transfer report")
    transfer = (
        (read(args.transfer_request), read(args.transfer_report)) if args.transfer_request else None
    )
    extra_guard = transfer_decision(study, report, *transfer)[1] if transfer else []
    ancestors = [
        row for path in args.ancestor_request for row in read(path)["internal"]["contexts"]
    ]
    fresh = select(
        read(args.pool),
        [*ancestors, *study["contexts"], *study["campaign"].get("history", []), *extra_guard],
        seed=args.id,
        rounds=args.rounds,
        sizes=args.sizes,
        lengths=args.lengths,
    )
    next_request = continuation(
        prior,
        report,
        fresh,
        id=args.id,
        max_regions=args.max_regions,
        ancestors=ancestors,
        transfer=transfer,
    )
    with Path(args.out).open("x", encoding="utf8") as f:
        json.dump(next_request, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
