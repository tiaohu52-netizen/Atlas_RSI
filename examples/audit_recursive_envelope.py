"""Independent audit of the recursive (Lipschitz-envelope) study against exhaustive ground truth.

Run from the repository root:
    python -m examples.audit_recursive_envelope "$ATLAS_WORK/experimental-architectures-20261125"
Question answered: the recursion fitted an envelope with 59 of 256 cube vertices and reported
`audit_points: []`, so its extrapolation to the other 197 vertices was never checked. The sibling case
`architecture` measured all 256 vertices, and its fitted model reproduces the TorchScript source to 1e-14,
so the untouched vertices have ground truth already on disk. This script compares the envelope with it.
Nothing here calls the model; every number comes from the saved reports.
"""

import argparse
import json
import math
from pathlib import Path


def load(out, name):
    return json.loads((out / name).read_text(encoding="utf8"))


def fitted_at(terms, changed):
    """Value of the fitted model at a cube vertex: sum of terms whose axes are inside the vertex."""
    width = len(terms[0]["coefficient"])
    values = [0.] * width
    changed = set(changed)
    for term in terms:
        if set(term["axes"]) <= changed:
            values = [a + b for a, b in zip(values, term["coefficient"])]
    return values


def cube(axes):
    """Every vertex of the Boolean cube as (coordinate tuple, changed-axis names)."""
    for mask in range(1 << len(axes)):
        point = tuple((mask >> i) & 1 for i in range(len(axes)))
        yield point, [axes[i] for i in range(len(axes)) if mask >> i & 1]


def envelope(samples, constant, point):
    """McShane lower and Whitney upper extension in the coordinate sup norm, as atlas_runtime does."""
    lower, upper = [-math.inf] * len(next(iter(samples.values()))), [math.inf] * len(next(iter(samples.values())))
    for x, y in samples.items():
        radius = 0. if x == point else constant * max(abs(a - b) for a, b in zip(x, point))
        for j, center in enumerate(y):
            lower[j] = max(lower[j], center - radius)
            upper[j] = min(upper[j], center + radius)
    return lower, upper


def main(out):
    root = load(out, "recursion.json")["recursive_study"]
    truth_case = load(out, "architecture.json")["experiment"]["specimen"]
    axes = truth_case["axes"]
    truth = {point: fitted_at(truth_case["terms"], changed) for point, changed in cube(axes)}
    width = len(next(iter(truth.values())))
    constant = root["specimen"]["lipschitz"]
    samples = {tuple(row["point"]): row["value"] for row in root["specimen"]["samples"]}

    # 1. Do the anchors the recursion used agree with exhaustive ground truth?
    anchor_error = max(max(abs(a - b) for a, b in zip(values, truth[point])) for point, values in samples.items())

    # 2. The smallest nonzero distance in a Boolean cube is 1, so the radius carries no positional information.
    unobserved = [point for point in truth if point not in samples]
    radii = {max(abs(a - b) for a, b in zip(x, point)) for point in unobserved for x in samples}

    # 3. Is the fitted constant a valid bound over all vertices, and where does the envelope miss?
    minimal_constant = max(max(col) - min(col) for col in zip(*truth.values()))
    misses, worst_miss, widths, excluded = 0, 0., [], []
    ranges = [max(col) - min(col) for col in zip(*truth.values())]
    columns = [tuple(col) for col in zip(*truth.values())]
    floor, ceil = [min(col) for col in columns], [max(col) for col in columns]
    total_range = sum(ranges)
    for point in unobserved:
        lower, upper = envelope(samples, constant, point)
        for j, value in enumerate(truth[point]):
            gap = max(lower[j] - value, value - upper[j])
            if gap > 1e-9:
                misses += 1
                worst_miss = max(worst_miss, gap)
        widths.append(sum(upper[j] - lower[j] for j in range(width)))
        excluded.append(sum(max(0., lower[j] - floor[j]) + max(0., ceil[j] - upper[j]) for j in range(width)))

    # 4. The objective the recursion searches on is envelope width at an unobserved point. On a Boolean
    #    cube every unobserved vertex sits at distance exactly 1 from every anchor, so width cannot vary.
    distinct_widths = {round(sum(hi - lo for lo, hi in zip(*envelope(samples, constant, p))), 9)
                       for p in unobserved}

    # 5. Same degeneracy inside the virtual children: every query in a node returned one value.
    nodes = [node for row in root["rounds"] for node in (row.get("virtual_nodes") or [])]
    flat_nodes = [node for node in nodes
                  if len({round(s["value"][0], 12) for s in node["specimen"]["samples"]}) == 1]
    by_level = {}
    for node in nodes:
        stat = by_level.setdefault(node["level"], dict(nodes=0, flat=0, candidates=set()))
        stat["nodes"] += 1
        stat["flat"] += len({round(s["value"][0], 12) for s in node["specimen"]["samples"]}) == 1
        stat["candidates"].add(tuple(node["candidate"]))

    report = dict(
        vertices=len(truth), anchors=len(samples), unobserved=len(unobserved), readouts=width,
        anchor_max_error=anchor_error,
        distinct_distances_from_unobserved_to_anchors=sorted(radii),
        fitted_lipschitz=constant, minimal_valid_lipschitz=minimal_constant,
        slope_underestimate_factor=(minimal_constant / constant if constant else None),
        envelope_misses_at_unobserved=misses,
        envelope_readouts_checked=len(unobserved) * width,
        worst_miss_by=worst_miss,
        miss_rate=misses / (len(unobserved) * width),
        mean_envelope_width=sum(widths) / len(widths),
        mean_true_total_range=total_range,
        mean_range_excluded_by_envelope=sum(excluded) / len(excluded),
        informativeness_share=sum(excluded) / len(excluded) / total_range if total_range else None,
        distinct_envelope_widths_over_unobserved=sorted(distinct_widths),
        virtual_nodes=len(nodes),
        nodes_with_constant_objective=len(flat_nodes),
        per_level={str(level): dict(nodes=stat["nodes"], constant_objective=stat["flat"],
                                    distinct_candidates=len(stat["candidates"]))
                   for level, stat in sorted(by_level.items())},
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    verdict = ("the envelope extrapolates validly" if not misses and minimal_constant <= constant * 1.0001
               else "the envelope overstates what 59 of 256 vertices support")
    print(f"verdict: {verdict} (fitted slope {constant:.4f} vs minimal valid slope {minimal_constant:.4f}; "
          f"{misses} of {len(unobserved) * width} unobserved readouts fall outside)")
    if len(distinct_widths) == 1:
        print("note: envelope width is identical at every unobserved vertex, so the recursive search has "
              "nothing to discriminate on this input domain")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    main(args.directory.resolve())
