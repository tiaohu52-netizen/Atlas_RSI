"""Calibrate the Lipschitz-envelope metric on measured fictions, without calling any model.

Run from the repository root:
    python -m examples.calibrate_envelope_metric "$ATLAS_WORK/experimental-architectures-20261125"
Why: `recursive_study` measures envelope width to choose where to spend a call, and it uses the coordinate
sup norm (atlas_runtime/specimens/envelope.py:distance). On a Boolean cube every distinct pair of vertices is
at sup distance exactly 1, so width cannot vary and the choice carries no information. The fictions already on
disk give the ground truth at every vertex, which a real model cannot, so both halves of the tradeoff — does
the envelope hold, and how much of the truth does it exclude — are measurable here.

This script sweeps candidate metrics against measurement budget on every stored specimen. Nothing is fitted to
the sweep: each row reports validity and informativeness of the extremal extension built from random anchors.
"""

import argparse
import json
from pathlib import Path

import numpy as np

CASES = ("architecture", "training", "edit-no-value", "trained-150", "trained-600", "loop-only", "state-only")
METRICS = {  # distance on the declared coordinate box; all axes here are binary corners
    "sup": lambda a, b: np.max(np.abs(a - b), axis=-1),
    "hamming": lambda a, b: np.sum(np.abs(a - b), axis=-1),
    "euclid": lambda a, b: np.sqrt(np.sum((a - b) ** 2, axis=-1)),
}


def load(out, name):
    return json.loads((out / f"{name}.json").read_text(encoding="utf8"))


def surface(specimen):
    """Every cube vertex of one fitted specimen as (coordinates, values)."""
    axes, terms = specimen["axes"], specimen["terms"]
    width = len(terms[0]["coefficient"])
    index = {axis: i for i, axis in enumerate(axes)}
    count = 1 << len(axes)
    values = np.zeros((count, width))
    for term in terms:
        bits = sum(1 << index[axis] for axis in term["axes"])
        for vertex in range(count):
            if vertex & bits == bits:  # the term applies wherever its axes are all flipped on
                values[vertex] += term["coefficient"]
    coords = np.array([[(vertex >> i) & 1 for i in range(len(axes))] for vertex in range(count)], dtype=float)
    return coords, values


def distance(coords, metric):
    pair = METRICS[metric]
    return np.array([pair(coords, c) for c in coords])


def evaluate(coords, values, dist, anchors, budget_label):
    """Extremal extension from an anchor subset: does it hold, and how much truth does it exclude?"""
    anchors = np.array(sorted(anchors))
    rest = np.array(sorted(set(range(len(values))) - set(anchors)))
    if not len(rest):
        return None
    delta = np.abs(values[:, None, :] - values[None, :, :]).max(axis=2)  # readout sup difference per pair
    with np.errstate(divide="ignore", invalid="ignore"):
        slope = np.where(dist > 0, delta / np.where(dist > 0, dist, 1), 0.)
    constant = slope[np.ix_(anchors, anchors)].max()
    if not np.isfinite(constant) or constant <= 0:
        return None
    lower = (values[anchors][:, None, :] - constant * dist[np.ix_(anchors, rest)][:, :, None]).max(axis=0)
    upper = (values[anchors][:, None, :] + constant * dist[np.ix_(anchors, rest)][:, :, None]).min(axis=0)
    truth = values[rest]
    inside = np.mean((truth >= lower - 1e-9) & (truth <= upper + 1e-9))
    empty = float(np.mean(np.any(lower > upper + 1e-9, axis=1)))
    low, high = values.min(axis=0), values.max(axis=0)
    excluded = (np.maximum(0., lower - low) + np.maximum(0., high - upper)).sum(axis=1)
    width = (high - low).sum()
    return dict(anchors=len(anchors), unobserved=len(rest), slope=float(constant),
                valid_share=float(inside), empty_share=empty,
                excluded_share=float(excluded.mean() / width),
                mean_width=float(np.mean((upper - lower).sum(axis=1))),
                true_total_range=float(width), budget=budget_label)


def sweep(out):
    rows, atlas_row = [], {}
    anchors_by_case = {}
    if (out / "recursion.json").exists():
        study = json.loads((out / "recursion.json").read_text(encoding="utf8"))["recursive_study"]
        anchors_by_case["architecture"] = {tuple(row["point"]) for row in study["specimen"]["samples"]}
    for case in CASES:
        specimen = load(out, case)["experiment"]["specimen"]
        coords, values = surface(specimen)
        for metric, dist in ((m, distance(coords, m)) for m in METRICS):
            for size in (4, 8, 16, 32, 64, 128, 192):
                if size >= len(values) - 1:
                    continue
                samples = [evaluate(coords, values, dist, set(rng.choice(len(values), size, replace=False).tolist()),
                                    f"random-{size}")
                           for rng in (np.random.default_rng(1000 + i) for i in range(8))]
                samples = [s for s in samples if s]
                if not samples:
                    continue
                rows.append(dict(case=case, metric=metric, anchors=size,
                                 slope=float(np.mean([s["slope"] for s in samples])),
                                 valid_share=float(np.mean([s["valid_share"] for s in samples])),
                                 empty_share=float(np.mean([s["empty_share"] for s in samples])),
                                 excluded_share=float(np.mean([s["excluded_share"] for s in samples])),
                                 mean_width=float(np.mean([s["mean_width"] for s in samples]))))
            if case in anchors_by_case:
                lookup = {tuple(c): i for i, c in enumerate(coords.astype(int).tolist())}
                anchors = {lookup[p] for p in anchors_by_case[case] if p in lookup}
                row = evaluate(coords, values, dist, anchors, "atlas-anchor-set")
                if row:
                    atlas_row.setdefault(case, {})[metric] = dict(case=case, metric=metric, **row)
    return rows, atlas_row


def main(out):
    rows, atlas_row = sweep(out.resolve())
    (out / "envelope_metric_calibration.json").write_text(json.dumps(
        dict(cases=list(CASES), metrics=list(METRICS), random_anchor_sweep=rows, atlas_anchor_set=atlas_row),
        ensure_ascii=False, indent=2), encoding="utf8")
    print(f"{'case':<13}{'metric':<9}{'anchors':>8}{'slope':>10}{'valid':>8}{'empty':>8}{'excluded':>10}{'width':>10}")
    for row in rows:
        if row["anchors"] in (16, 64, 192) or row["case"] == "architecture":
            print(f"{row['case']:<13}{row['metric']:<9}{row['anchors']:>8}{row['slope']:>10.3f}"
                  f"{row['valid_share']:>8.4f}{row['empty_share']:>8.4f}{row['excluded_share']:>10.4f}{row['mean_width']:>10.1f}")
    print("\nthe anchor set Atlas actually used (59 of 256), rebuilt under each candidate metric:")
    for case, per_metric in atlas_row.items():
        for metric, row in per_metric.items():
            print(f"  {case:<13}{metric:<9} slope {row['slope']:.4f} | valid {row['valid_share']:.4f} "
                  f"| empty {row['empty_share']:.4f} | excluded share {row['excluded_share']:.4f} "
                  f"| width {row['mean_width']:.1f} vs true range {row['true_total_range']:.1f}")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    main(args.directory)
