"""torch64 measurement containment certificate (direction D step 2 remainder).

The certified interval evaluator's soundness claim is about the PHYSICAL model, not
just the mpf reference: torch float64 measurements of the artifact must fall inside
the certified enclosures at the same knob point. Chain of soundness:
exact capture == mpf reference (bit-level, test_exact_graph) and mpf truth inside
enclosure (same suite) — this test closes the last link: physical torch64 inside
enclosure, with the |torch64 - mpf| float gap quantified and reported.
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

from examples.exact_graph import Capture, forward, evaluate_iv
from examples.panopticon_reference import load_weights, forward as mpf_forward

mp.dps = 40

TOKENS = [3, 11, 5, 29]
SHADOW = [Fraction(1, 3), Fraction(1, 7), Fraction(5, 11), Fraction(2, 5)]


def _torch64_logits():
    import torch
    from examples.probe_region_decomposition import torch_clone
    module = torch.jit.load(str(ARTIFACT)).eval()
    clone = torch_clone(module, with_logits=True)
    knobs = [float(v) for v in SHADOW]
    _, logits = clone(TOKENS, torch.tensor(knobs, dtype=torch.float64))
    return logits


def test_torch64_measurements_inside_certified_enclosures():
    cap = Capture(ARTIFACT)
    knobs = [cap.constant(v) for v in SHADOW]
    captured = forward(cap, TOKENS, knobs)
    reference_weights = load_weights(ARTIFACT)
    exact_knobs = [mpf(v.numerator) / mpf(v.denominator) for v in SHADOW]
    truth = mpf_forward(reference_weights, TOKENS, exact_knobs)
    torch_logits = _torch64_logits()

    mp.dps = 20
    from mpmath import iv
    iv.dps = 20
    cache = {}
    worst_float_gap = mpf(0)
    checked = 0
    for t, j in ((0, 0), (0, 17), (1, 5), (2, 11), (3, 17), (3, 31)):
        enclosure = evaluate_iv(cap.dag, captured[t][j].node, cache=cache)
        measured = mpf(float(torch_logits[t][j]))
        assert enclosure.a <= measured <= enclosure.b, (
            f"torch64 measurement escaped the certified enclosure at ({t},{j}): "
            f"{measured} not in [{enclosure.a}, {enclosure.b}]"
        )
        gap = abs(measured - mpf(truth[t][j]))
        worst_float_gap = max(worst_float_gap, gap)
        # mpf truth itself must be inside too (both occupants of the same enclosure)
        assert enclosure.a <= mpf(truth[t][j]) <= enclosure.b
        checked += 1
    mp.dps = 40
    assert checked == 6, "test not vacuous"
    # float64 arithmetic noise on this depth of computation: quantified, not assumed
    assert worst_float_gap < mpf(10) ** (-8), f"torch64/mpf gap {worst_float_gap} suspiciously large"


def test_enclosure_width_dominates_float_gap():
    """The enclosure must be wide enough that float noise cannot manufacture escapes —
    a structural margin argument, not a lucky sample."""
    cap = Capture(ARTIFACT)
    knobs = [cap.constant(v) for v in SHADOW]
    captured = forward(cap, TOKENS, knobs)
    torch_logits = _torch64_logits()
    reference_weights = load_weights(ARTIFACT)
    exact_knobs = [mpf(v.numerator) / mpf(v.denominator) for v in SHADOW]
    truth = mpf_forward(reference_weights, TOKENS, exact_knobs)
    mp.dps = 20
    from mpmath import iv
    iv.dps = 20
    cache = {}
    enclosure = evaluate_iv(cap.dag, captured[3][17].node, cache=cache)
    width = abs(enclosure.b - enclosure.a)
    gap = abs(mpf(float(torch_logits[3][17])) - mpf(truth[3][17]))
    mp.dps = 40
    assert width > 1000 * gap, f"margin too thin: width {width} vs float gap {gap}"
