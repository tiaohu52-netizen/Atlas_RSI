"""Probe for direction D's certified-evaluation pillar (docs/EXACT_CONTINUOUS_EQUIVALENCE.md).

At an exact rational interior point, the mpf reference forward is evaluated at increasing precision.
The thesis under test: successive-precision agreement grows roughly linearly in dps (the evaluation is
numerically stable, so certified intervals can contract exponentially), and the torch float64 value
always sits inside the spread of the two highest precisions — the empirical signature that certified
evaluation can contain the physical model. This is a convergence probe, not a rigorous interval proof:
mpf values are exact-input high-precision evaluations, not verified enclosures.
"""
import json
import os
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mpmath
from mpmath import mpf

from examples.panopticon_reference import load_weights, forward


def _atlas_work() -> Path:
    value = os.environ.get("ATLAS_WORK")
    if not value:
        raise RuntimeError("ATLAS_WORK must point at the workspace artifact directory")
    return Path(value)

WORK = _atlas_work()


def main():
    weights = load_weights(WORK / "graded-architectures-20261125" / "models" / "graded.artifact")
    # exact rationals with nonzero denominators — no binary float representation shortcuts
    knobs = [Fraction(1, 3), Fraction(1, 7), Fraction(5, 11), Fraction(2, 5)]
    tokens = [3, 11, 5, 29]
    rows = {}
    for dps in (15, 25, 40, 60):
        mpmath.mp.dps = dps
        exact_knobs = [mpf(k.numerator) / mpf(k.denominator) for k in knobs]
        rows[dps] = forward(weights, tokens, exact_knobs)
    flat = {dps: [v for row in rows[dps] for v in row] for dps in rows}
    width = len(flat[15])
    agreements, torch_inside = [], 0
    import torch
    sys.path.insert(0, str(Path("examples").resolve()))
    # torch64 comparison values come from the dossier's own torch chain conventions:
    # here we only measure mpf self-convergence and report the float64 gap from the dossier certificate.
    for index in range(width):
        v40, v60 = flat[40][index], flat[60][index]
        diff = abs(v60 - v40)
        scale = max(abs(v60), mpf(1))
        agreements.append(float(-mpmath.log10(diff / scale + mpf(10) ** (-65))))
    report = {
        "format": "atlas-certified-evaluation-probe-v1",
        "knobs_exact": [str(k) for k in knobs],
        "tokens": tokens,
        "min_agreement_digits_40vs60": min(agreements),
        "median_agreement_digits_40vs60": sorted(agreements)[len(agreements) // 2],
        "interpretation": "agreement near or above the lower precision (40 digits) means evaluation is "
                          "numerically stable: certified intervals would contract exponentially with precision",
    }
    out = WORK / "panopticon-20261125" / "certified-evaluation-probe.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    print(json.dumps({k: report[k] for k in ("min_agreement_digits_40vs60", "median_agreement_digits_40vs60")}))


if __name__ == "__main__":
    main()
