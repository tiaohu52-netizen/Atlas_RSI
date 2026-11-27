from __future__ import annotations

import json
from fractions import Fraction
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / "work" / "panopticon-20261125"
STATES = {
    "atlas256": WORK / "certified-constants-atlas256.jsonl",
    "trained75": WORK / "certified-constants-trained75-atlas256.jsonl",
    "trained300": WORK / "certified-constants-trained300-atlas256.jsonl",
}
OUT = WORK / "margin-order-theorem.json"


def load_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def bracket(plane):
    low, high = plane["bracket"]
    return Fraction(low), Fraction(high)


def overlap(left, right):
    return max(left[0], right[0]) <= min(left[1], right[1])


def clusters(row):
    items = [{"decision": plane["decision"], "pair": tuple(plane["pair"]), "interval": bracket(plane)}
             for plane in row["planes"] if "bracket" in plane]
    groups = []
    for item in items:
        merged = [group for group in groups if any(overlap(item["interval"], member["interval"]) for member in group)]
        merged_members = [item]
        for group in merged:
            merged_members.extend(group)
            groups.remove(group)
        groups.append(merged_members)
    result = []
    for group in groups:
        low = max(member["interval"][0] for member in group)
        high = min(member["interval"][1] for member in group)
        result.append({
            "decisions": sorted(member["decision"] for member in group),
            "pairs": sorted({member["pair"] for member in group}, key=str),
            "multiplicity": len(group),
            "interval": (low, high) if low <= high else None,
        })
    return result


def ordering(planes):
    proven = 0
    ambiguous = []
    for left, right in combinations(planes, 2):
        if left["interval"] is None or right["interval"] is None:
            ambiguous.append([left["decisions"], right["decisions"]])
            continue
        low_a, high_a = left["interval"]
        low_b, high_b = right["interval"]
        if high_a < low_b or high_b < low_a:
            proven += 1
        else:
            ambiguous.append([left["decisions"], right["decisions"]])
    return proven, ambiguous


def state_report(rows):
    plane_total = 0
    proven_total = 0
    ambiguous_total = 0
    multiplicity = {}
    per_sequence = {}
    for row in rows:
        planes = clusters(row)
        proven, ambiguous = ordering(planes)
        plane_total += len(planes)
        proven_total += proven
        ambiguous_total += len(ambiguous)
        for plane in planes:
            multiplicity[plane["multiplicity"]] = multiplicity.get(plane["multiplicity"], 0) + 1
        per_sequence[tuple(row["tokens"])] = {
            "planes": [{"decisions": plane["decisions"], "pairs": [list(pair) for pair in plane["pairs"]],
                        "multiplicity": plane["multiplicity"],
                        "bracket": None if plane["interval"] is None else [str(plane["interval"][0]),
                                                                           str(plane["interval"][1])]}
                       for plane in planes],
            "proven_pairs": proven,
            "ambiguous_pairs": ambiguous,
        }
    return {
        "rows": len(rows),
        "distinct_planes": plane_total,
        "proven_orderings": proven_total,
        "ambiguous_orderings": ambiguous_total,
        "multiplicity": dict(sorted(multiplicity.items())),
        "per_sequence": per_sequence,
    }


def midpoint(interval):
    return (interval[0] + interval[1]) / 2


def identity_report(state_rows):
    names = sorted(state_rows)
    reference = names[0]
    token_sets = [set(state_rows[name]) for name in names]
    common = set.intersection(*token_sets)
    matched = 0
    reshuffled = 0
    ambiguous = 0
    unmatched = 0
    pair_matched = 0
    pair_unmatched = 0
    displacements = []
    pair_displacements = []
    changes = []
    for tokens in sorted(common):
        planes = {name: [plane for plane in clusters(state_rows[name][tokens])
                         if plane["interval"] is not None] for name in names}
        for ref in planes[reference]:
            for name in names[1:]:
                candidates = [plane for plane in planes[name]
                              if set(plane["decisions"]) & set(ref["decisions"])]
                if not candidates:
                    unmatched += 1
                else:
                    scored = sorted((abs(midpoint(plane["interval"]) - midpoint(ref["interval"])), index, plane)
                                    for index, plane in enumerate(candidates))
                    distance, _, chosen = scored[0]
                    if len(scored) > 1 and scored[1][0] == distance:
                        ambiguous += 1
                    matched += 1
                    displacements.append(float(distance))
                    if tuple(chosen["pairs"]) != tuple(ref["pairs"]):
                        reshuffled += 1
                        changes.append({"tokens": tokens, "decision": ref["decisions"],
                                        "reference_pairs": [list(pair) for pair in ref["pairs"]],
                                        "state": name,
                                        "state_pairs": [list(pair) for pair in chosen["pairs"]]})
                by_pair = [plane for plane in planes[name]
                           if set(plane["pairs"]) & set(ref["pairs"])]
                if by_pair:
                    pair_matched += 1
                    pair_displacements.append(float(min(
                        abs(midpoint(plane["interval"]) - midpoint(ref["interval"])) for plane in by_pair)))
                else:
                    pair_unmatched += 1
    return {
        "common_sequences": len(common),
        "matched_planes": matched,
        "reshuffled_pair_labels": reshuffled,
        "ambiguous_matches": ambiguous,
        "unmatched_planes": unmatched,
        "max_displacement": max(displacements) if displacements else None,
        "mean_displacement": sum(displacements) / len(displacements) if displacements else None,
        "pair_channel_matched": pair_matched,
        "pair_channel_unmatched": pair_unmatched,
        "pair_channel_max_displacement": max(pair_displacements) if pair_displacements else None,
        "pair_channel_mean_displacement": (sum(pair_displacements) / len(pair_displacements)
                                           if pair_displacements else None),
        "pair_changes": changes,
    }


def main():
    state_rows = {name: {tuple(row["tokens"]): row for row in load_rows(path)} for name, path in STATES.items()}
    reports = {name: state_report(list(rows.values())) for name, rows in state_rows.items()}
    identity = identity_report(state_rows)
    report = {
        "format": "atlas-margin-order-v1",
        "states": {name: {key: value for key, value in item.items() if key != "per_sequence"}
                   for name, item in reports.items()},
        "identity": identity,
        "holds": all(item["ambiguous_orderings"] == 0 for item in reports.values()),
    }
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({name: {key: value for key, value in item.items() if key != "per_sequence"}
                      for name, item in reports.items()}, indent=2))
    print(json.dumps({key: value for key, value in identity.items() if key != "pair_changes"}, indent=2))
    print("holds:", report["holds"], "->", OUT)


if __name__ == "__main__":
    main()