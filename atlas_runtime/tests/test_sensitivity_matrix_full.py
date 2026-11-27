"""Full-output sensitivity matrix coverage regression.

certified_sensitivity_matrix supports all positions in one sweep sharing the affine
cache. This test locks the full-coverage contract: every position x output x knob
present and well-formed, soundness spot-validated against mpf finite differences
across positions (not just one position as in the single-position regression).
"""
import os
import sys
from fractions import Fraction
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

_WORK = Path(os.environ["ATLAS_WORK"]) if os.environ.get("ATLAS_WORK") else None
ARTIFACT = (_WORK / "graded-architectures-20261125/models/graded.artifact") if _WORK else Path("")
pytestmark = pytest.mark.skipif(not (_WORK and ARTIFACT.is_file()), reason="external graded artifact not supplied via ATLAS_WORK")

from mpmath import mp, mpf

from examples.exact_graph import Capture, certified_sensitivity_matrix
from examples.panopticon_reference import load_weights, forward as mpf_forward

mp.dps = 40

TOKENS = [3, 11, 5, 29]
SHADOW = [Fraction(1, 3), Fraction(1, 7), Fraction(5, 11), Fraction(2, 5)]
BOX = [(Fraction(7, 24), Fraction(3, 8)), (Fraction(1, 16), Fraction(3, 16)),
       (Fraction(5, 12), Fraction(1, 2)), (Fraction(3, 8), Fraction(1, 2))]


def test_full_position_matrix_complete_and_spot_sound():
    cap = Capture(ARTIFACT)
    report = certified_sensitivity_matrix(cap, TOKENS, SHADOW, BOX)
    assert report["status"] == "certified"
    matrix = report["matrix"]
    # completeness: all 4 positions, all 32 outputs, all 4 knobs, well-formed intervals
    assert sorted(matrix.keys()) == [0, 1, 2, 3]
    entries = 0
    for t in range(4):
        assert len(matrix[t]) == 32, f"position {t} has {len(matrix[t])} outputs, expected 32"
        for j in range(32):
            row = matrix[t][j]
            for k in range(4):
                interval = row[f"k{k}"]
                assert interval["lower"] <= interval["upper"], f"inverted interval at ({t},{j},k{k})"
                entries += 1
    assert entries == 4 * 32 * 4, "test not vacuous"

    # soundness spot-check across DIFFERENT positions (finite differences must land inside)
    reference_weights = load_weights(ARTIFACT)

    def mpf_point(values):
        return [mpf(v.numerator) / mpf(v.denominator) for v in values]

    h = Fraction(1, 10 ** 9)
    for t, j, k in ((0, 3, 0), (1, 17, 1), (2, 29, 2), (3, 7, 3)):
        plus, minus = list(SHADOW), list(SHADOW)
        plus[k] += h
        minus[k] -= h
        high = mpf_forward(reference_weights, TOKENS, mpf_point(plus))[t][j]
        low = mpf_forward(reference_weights, TOKENS, mpf_point(minus))[t][j]
        fd = float((mpf(high) - mpf(low)) / (2 * mpf(10) ** (-9)))
        interval = matrix[t][j][f"k{k}"]
        assert interval["lower"] - 1e-6 <= fd <= interval["upper"] + 1e-6, (
            f"soundness violation at ({t},{j},k{k}): fd {fd} outside {interval}"
        )
