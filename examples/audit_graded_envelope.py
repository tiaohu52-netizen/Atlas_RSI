"""Measure what the Lipschitz recursion can actually say on binary knobs versus graded knobs.

Run from the repository root:
    python -m examples.audit_graded_envelope --binary "$ATLAS_WORK/experimental-architectures-20261125" --graded "$ATLAS_WORK/graded-architectures-20261125"
Both families were studied with the same tool and a comparable call budget. The difference is the domain:
the first declares int64 switches, so its recorded coordinates only ever take two levels and the sup-norm
distance between distinct points is the constant 1; the second declares float64 knobs, so distance varies.
This script does not re-run Atlas. It rebuilds each envelope from the saved anchors and tests it against
ground truth: for the binary family that truth is the exhaustive 256-vertex table already on disk, and for
the graded family it is an independent TorchScript forward at sampled points, which is affordable only
because the model is a fiction.

Reported per family: the spread of envelope widths (the quantity the recursion searches to minimize), the share
of probes where the envelope holds, and the share of the true value range the envelope rules out.
"""

import argparse
import json
import math
import random
from pathlib import Path

import torch


def envelope(samples, constant, point):
    """McShane and Whitney extremal extension in the coordinate sup norm, as specimens/envelope.py does."""
    width = len(next(iter(samples.values())))
    lower, upper = [-math.inf] * width, [math.inf] * width
    for x, y in samples.items():
        radius = constant * max(abs(a - b) for a, b in zip(x, point))
        for j, center in enumerate(y):
            lower[j] = max(lower[j], center - radius)
            upper[j] = min(upper[j], center + radius)
    return lower, upper


def grade(widths, valid, excluded, distances):
    mean = sum(widths) / len(widths)
    spread = math.sqrt(sum((w - mean) ** 2 for w in widths) / len(widths))
    return dict(probes=len(widths), distinct_distances=len(distances), distinct_widths=len({round(w, 9) for w in widths}),
                mean_width=mean, width_cv=spread / mean if mean else None,
                holds_share=valid / len(widths), excluded_range_share=sum(excluded) / len(excluded))


def audit_binary(directory, probes):
    truth_case = json.loads((directory / "architecture.json").read_text(encoding="utf8"))["experiment"]["specimen"]
    axes, terms = truth_case["axes"], truth_case["terms"]
    width = len(terms[0]["coefficient"])

    def fitted(changed):
        values = [0.] * width
        for term in terms:
            if set(term["axes"]) <= changed:
                values = [a + b for a, b in zip(values, term["coefficient"])]
        return values

    truth = {}
    for mask in range(1 << len(axes)):
        point = tuple((mask >> i) & 1 for i in range(len(axes)))
        truth[point] = fitted({axes[i] for i in range(len(axes)) if mask >> i & 1})
    study = json.loads((directory / "recursion.json").read_text(encoding="utf8"))["recursive_study"]
    return measure(study, truth, axes)


def audit_graded(directory, probes, seed):
    report = json.loads((directory / "graded.json").read_text(encoding="utf8"))["experiment"]
    study = json.loads((directory / "graded-recursion.json").read_text(encoding="utf8"))["recursive_study"]
    axes, reference = report["axes"], report["specimen"]["reference"]
    module = torch.jit.load(str(directory / "models" / "graded.artifact")).eval()
    leaves = report["specimen"]["readout"]["leaves"]

    def described(descriptor):
        return torch.tensor(descriptor["values"], dtype=getattr(torch, descriptor["dtype"].split(".")[-1]))

    def build(levels):
        args = {k: described(v).clone() for k, v in reference["inputs"].items()}
        for name, amount in zip(axes, levels):
            key, _, index = name.rpartition("[")
            position = int(index[:-1])
            slot = args[key].reshape(-1)[position]
            other = described(reference["alternatives"][key]).reshape(-1)[position]
            if slot.is_floating_point():
                args[key].reshape(-1)[position] = slot.double() + (other.double() - slot.double()) * amount
            else:
                args[key].reshape(-1)[position] = other if amount >= .5 else slot
        with torch.inference_mode():
            raw = module(**args)
        values = []
        for leaf in leaves:
            values.extend(raw.reshape(-1)[leaf["indices"]].double().tolist())
        return values

    rng = random.Random(seed)
    truth = {}
    while len(truth) < probes:
        point = tuple(round(rng.uniform(0., 1.), 6) if axis.startswith("knobs") else float(rng.getrandbits(1))
                      for axis in axes)
        if point not in truth:
            truth[point] = build(point)
    return measure(study, truth, axes)


def measure(study, truth, axes):
    spec = study["specimen"]
    constant = spec["lipschitz"]
    samples = {tuple(row["point"]): row["value"] for row in spec["samples"]}
    columns = list(zip(*truth.values()))
    low, high = [min(c) for c in columns], [max(c) for c in columns]
    total = sum(h - l for h, l in zip(high, low)) or 1.
    widths, valid, excluded, distances = [], 0, [], set()
    for point, values in truth.items():
        if point in samples:
            continue
        lower, upper = envelope(samples, constant, point)
        if not all(math.isfinite(a) and math.isfinite(b) and a <= b for a, b in zip(lower, upper)):
            continue
        distances.update({round(max(abs(a - b) for a, b in zip(x, point)), 9) for x in samples})
        widths.append(sum(u - l for l, u in zip(lower, upper)))
        valid += all(l - 1e-9 <= v <= u + 1e-9 for l, u, v in zip(lower, upper, values))
        excluded.append(sum(max(0., l - lo) + max(0., hi - u) for l, u, lo, hi in zip(lower, upper, low, high)) / total)
    return dict(anchors=len(samples), slope=constant, axes=len(axes), **grade(widths, valid, excluded, distances))


def main(binary, graded, probes):
    rows = dict(binary=audit_binary(binary, probes), graded=audit_graded(graded, probes, 7))
    print(json.dumps(rows, indent=2, ensure_ascii=False))
    for family, row in rows.items():
        print(f"{family:<7} anchors {row['anchors']:>3} | distinct distances {row['distinct_distances']:>3} "
              f"| distinct widths {row['distinct_widths']:>4} | width CV {row['width_cv']:.4f} "
              f"| holds {row['holds_share']:.4f} | range excluded {row['excluded_range_share']:.4f}")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--graded", required=True, type=Path)
    parser.add_argument("--probes", type=int, default=240)
    args = parser.parse_args()
    main(args.binary.resolve(), args.graded.resolve(), args.probes)
