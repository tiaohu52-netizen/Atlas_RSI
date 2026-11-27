"""Count the resolution actually present in every saved Lipschitz-envelope declaration.

Run from the repository root:
    python -m examples.scan_envelope_resolution work
Why: the extremal extension in atlas_runtime/specimens/envelope.py bounds a value by observed anchors plus
slope x distance, with distance measured in the coordinate sup norm. When every axis of a declaration only ever
takes its two endpoints, that distance is 1 for every distinct pair, so the bound does not depend on where the
unobserved point is: it collapses to one global band and the recursive search that spends calls to narrow it has
a constant objective. This scan reports how many stored declarations are in that regime, which decides whether a
fiction can serve the same purposes as a real model for envelope and recursion studies.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

FORMAT = "atlas-lipschitz-specimen-v1"


def walk(value, found):
    if isinstance(value, dict):
        if value.get("format") == FORMAT:
            found.append(value)
        for nested in value.values():
            walk(nested, found)
    elif isinstance(value, list):
        for nested in value:
            walk(nested, found)


def scan(root):
    rows = []
    for path in sorted(root.rglob("*.json")):
        if "__pycache__" in path.parts or path.name.endswith(".ndjson"):
            continue
        try:
            text = path.read_text(encoding="utf8", errors="ignore")
        except OSError:
            continue
        if FORMAT not in text:
            continue
        try:
            document = json.loads(text)
        except json.JSONDecodeError:
            continue
        found = []
        walk(document, found)
        for declaration in found:
            points = {tuple(row["point"]) for row in declaration["samples"]}
            levels = [len({point[i] for point in points}) for i in range(len(declaration["axes"]))]
            rows.append(dict(file=str(path), axes=len(declaration["axes"]), anchors=len(points),
                             lipschitz=float(declaration["lipschitz"]), role=declaration.get("role"),
                             max_levels=max(levels) if levels else 0,
                             degenerate=bool(levels) and max(levels) <= 2))
    return rows


def main(root):
    rows = scan(root.resolve())
    counts = Counter(row["degenerate"] for row in rows)
    summary = dict(
        declarations=len(rows), files=len({row["file"] for row in rows}),
        on_two_level_axes=counts[True], with_a_finer_axis=counts[False],
        degenerate_share=round(counts[True] / len(rows), 4) if rows else None,
        anchors_min=min((row["anchors"] for row in rows), default=None),
        anchors_median=sorted(row["anchors"] for row in rows)[len(rows) // 2] if rows else None,
        anchors_max=max((row["anchors"] for row in rows), default=None),
        axes_min=min((row["axes"] for row in rows), default=None),
        axes_max=max((row["axes"] for row in rows), default=None),
        single_anchor_declarations=sum(1 for row in rows if row["anchors"] < 2),
    )
    (root / "envelope_resolution_scan.json").write_text(
        json.dumps(dict(summary=summary, declarations=rows), ensure_ascii=False, indent=2), encoding="utf8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("\nresolutions present (distinct axis-level maxima):",
          dict(sorted(Counter(row["max_levels"] for row in rows).items())))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    main(args.directory)
