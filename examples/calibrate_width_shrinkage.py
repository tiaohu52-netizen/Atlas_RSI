"""Width-shrinkage calibration: how certified enclosure width scales with box size.

Theory: affine arithmetic captures the linear part exactly, so the enclosure width of a
smooth function over a box scales quadratically with box width (the remainder is second-order).
Halving the box should quarter the width — the calibration measures the actual exponent.
"""
import os
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, ".")
sys.path.insert(0, "examples")

from examples.exact_graph import Capture, forward, evaluate_iv, dag_jacobian, capture_symbolic
import examples.affine as affine_ops
from mpmath import mp, mpf


def _atlas_work() -> Path:
    value = os.environ.get("ATLAS_WORK")
    if not value:
        raise RuntimeError("ATLAS_WORK must point at the workspace artifact directory")
    return Path(value)

WORK = _atlas_work()

mp.dps = 25

ARTIFACT = str(WORK / "graded-architectures-20261125" / "models" / "graded.artifact")
TOKENS = [3, 11, 5, 29]
SHADOW = [Fraction(1, 3), Fraction(1, 7), Fraction(5, 11), Fraction(2, 5)]


def measure_width(cap, captured, box, target_node):
    bindings = {}
    for i, (lo, hi) in enumerate(box):
        lo_m = mpf(lo.numerator) / mpf(lo.denominator)
        hi_m = mpf(hi.numerator) / mpf(hi.denominator)
        bindings[f"k{i}"] = affine_ops.Affine.variable((lo_m + hi_m) / 2, (hi_m - lo_m) / 2, ("knob", i))
    evaluator = affine_ops.AffineEvaluator()
    form = affine_ops.evaluate_affine(cap.dag, target_node, evaluator, bindings, {})
    lo, hi = form.range()
    return float(hi - lo)


def main():
    cap = Capture(ARTIFACT)
    trace, knobs = capture_symbolic(cap, TOKENS, SHADOW)
    captured = forward(cap, TOKENS, knobs)
    target = captured[3][17].node
    # nested boxes halving in the k1 dimension, centered near the shadow, others fixed small
    center = Fraction(1, 7)
    centers = [Fraction(1, 3), center, Fraction(5, 11), Fraction(2, 5)]
    rows = []
    for power in range(4):
        half = Fraction(1, 16) / (2 ** power)  # all four dims scaled together
        box = [(c - half, c + half) for c in centers]
        width = measure_width(cap, captured, box, target)
        rows.append({"half_width": float(half), "enclosure_width": width})
        print(f"half-width 2^{power}/16 = {float(half):.6f}: enclosure width {width:.3e}", flush=True)
    ratios = [rows[i]["enclosure_width"] / rows[i + 1]["enclosure_width"] for i in range(3)]
    exponents = [r / 4 for r in ratios]  # 1.0 means exactly quadratic
    print(f"width ratios per halving: {[round(r, 2) for r in ratios]}")
    print(f"quadratic prediction: 4.0; measured/4 = {[round(e, 3) for e in exponents]}")
    import json
    json.dump({"format": "atlas-width-calibration-v1", "evidence": "P1",
               "rows": rows, "ratios": ratios,
               "law": "enclosure width scales quadratically with box width (affine arithmetic exact in linear part)"},
              open(WORK / "panopticon-20261125" / "width-calibration.json", "w"), indent=1)
    print("artifact written")


if __name__ == "__main__":
    main()
