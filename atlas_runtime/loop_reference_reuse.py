"""Reuse actual paired scores only when source identities and an ordinary forward in every stratum agree."""

from .cooperative_lineage import digest
from .loop_reference_stats import summarize


def reusable(receipt, raw, identities, results):
    if not receipt:
        return None
    p = receipt["provenance"]
    if (
        receipt["action"] != "channel_audit"
        or receipt["baseline"] != identities
        or p["manifest_sha256"] != raw["reference_corpus"]["sha256"]
        or p["source_sha256"] != raw["sources"]
        or p["tokenizer"] != raw["tokenizer"]
        or p["restored_root_digest"] != raw["root_digest"]
    ):
        return None
    indexed = {r["id"]: r for r in receipt["evidence"]["rows"]}
    if indexed.keys() != results.keys() or any(
        any(indexed[i][k] != r[k] for k in ("unit", "panel", "group", "target_tokens"))
        for i, r in results.items()
    ):
        return None
    return indexed


def measure_baseline(m, cases, name, counts, results, indexed):
    if not indexed:
        m.measure(cases, name, counts, results)
        return 0, 0
    chosen = {}
    for row in sorted(cases, key=lambda r: digest(r["id"])):
        chosen.setdefault((row["panel"], row["group"]), row)
    witnesses = list(chosen.values())
    checks = {c["id"]: {"scores": {}} for c in witnesses}
    m.measure(witnesses, "recheck/" + name, counts, checks)
    matched = all(
        checks[c["id"]]["scores"][f"recheck/{name}@{k}"]
        == indexed[c["id"]]["scores"][f"{name}@{k}"]
        for c in witnesses
        for k in counts
    )
    n = len(witnesses) * len(counts)
    if not matched:
        m.measure(cases, name, counts, results)
        return 0, n
    for id, row in results.items():
        for k in counts:
            arm = f"{name}@{k}"
            row["scores"][arm] = indexed[id]["scores"][arm]
    return len(cases) * len(counts), n


def compact_contrasts(rows, indexed, counts, protocol):
    out = {}
    for k in counts:
        paired = [
            dict(
                r,
                scores={
                    "previous": indexed[r["id"]]["scores"][f"compact@{k}"],
                    "current": r["scores"][f"compact@{k}"],
                },
            )
            for r in rows
        ]
        out[str(k)] = summarize(
            paired, dict(protocol, reference_version="previous", candidate_version="current")
        )
    return out
