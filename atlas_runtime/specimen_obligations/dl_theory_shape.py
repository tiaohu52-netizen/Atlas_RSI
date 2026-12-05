"""Obligation for the G3.1 double-descent shape claim.

The claim's positive case asserts a shape over the declared width sweep: the excess risk is
strictly higher at the widths that straddle the declared sample count than at the
under-parameterized end of the sweep, and strictly lower at the widest over-parameterized
width than at that straddling peak.  The obligation takes the sweep declaration from the call
the shipped pipeline makes (not from a literal), reads the curve the pipeline emits, recomputes
the ordering from those readings, and compares the shipped scorer's own positive verdict with
that recomputation.
"""

from __future__ import annotations

import math

from ..specimens.papers import pipelines
from ..specimens.papers import dl_theory
from .calls import recorded, request_declaring
from .ledger import MET, UNMEASURABLE, VIOLATED, reading, obligation

COMMAND = ("python -c \"import atlas_runtime.specimen_obligations as so; so.emit('%s')\"")
CLAIM = "specimens.g3_1.double_descent_shape"

#: The shipped dispatch table, captured once: a recorded call must reach the module that
#: defines the runner even when the live table is replaced for a negative control.
_RUNNERS = dict(pipelines.TRIPLET_DISPATCH)


def _reporting_module(claim_id):
    """The module that defines the shipped runner, so a recorded call sees its call site."""
    import importlib

    return importlib.import_module(_RUNNERS[claim_id].__module__)


def _finite(value):
    """A finite float, or None when the reading is not a number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(float(value)) else None


def _curve_by_width(curve):
    """The emitted excess-risk reading of every declared width, or None when one is missing."""
    if not isinstance(curve, list):
        return None
    rows = {}
    for row in curve:
        if not isinstance(row, dict):
            return None
        width = row.get("width")
        risk = _finite(row.get("empirical_excess_risk"))
        if not isinstance(width, int) or isinstance(width, bool) or risk is None:
            return None
        rows[width] = risk
    return rows


def g3_1_double_descent_shape():
    """The declared sweep's excess-risk ordering, decided against the declaration it passed in."""
    calls = []
    with recorded(_reporting_module("G3.1"), "double_descent", calls):
        trip = pipelines.TRIPLET_DISPATCH["G3.1"]()
    pos = trip["cases"]["pos"]
    request = request_declaring(calls, "widths") or {}
    samples = request.get("samples")
    widths = request.get("widths")
    by_w = _curve_by_width(pos.get("curve"))
    readings = []

    if by_w is None or not isinstance(samples, int) or not isinstance(widths, list) or not widths:
        for quantity in ("under.risk", "peak.risk", "tail.risk"):
            readings.append(reading(quantity, "production_reading", "sign", None, "> 0",
                                    "the emitted curve must carry a finite excess-risk reading "
                                    "for every declared width", UNMEASURABLE,
                                    reason="the emitted curve or the captured declaration is "
                                           "not readable"))
        readings.append(reading("differential.scored_verdict", "independent_reference",
                                "exact_rational", None, None,
                                "the scored positive verdict must equal the ordering recomputed "
                                "from the emitted curve", UNMEASURABLE,
                                reason="the emitted curve or the captured declaration is not readable"))
        return obligation(
            CLAIM, "atlas_runtime/specimens/papers/dl_theory.py:run_g3_1_triplet",
            "measurement_identity", readings, COMMAND % "g3_1_double_descent_shape",
            {"declared_sweep": {"samples": samples, "widths": widths}, "claim": trip["scores"].get("claim")})

    missing = [width for width in widths if width not in by_w]
    below = [width for width in widths if width < samples]
    above = [width for width in widths if width > samples]
    if missing or not below or not above:
        for quantity in ("under.risk", "peak.risk", "tail.risk"):
            readings.append(reading(quantity, "production_reading", "sign", None, "> 0",
                                    "the emitted curve must cover the declared sweep",
                                    UNMEASURABLE,
                                    reason="declared widths without a reading: %s" % missing))
        readings.append(reading("differential.scored_verdict", "independent_reference",
                                "exact_rational", None, None,
                                "the scored positive verdict must equal the ordering recomputed "
                                "from the emitted curve", UNMEASURABLE,
                                reason="the emitted curve does not cover the declared sweep"))
        return obligation(
            CLAIM, "atlas_runtime/specimens/papers/dl_theory.py:run_g3_1_triplet",
            "measurement_identity", readings, COMMAND % "g3_1_double_descent_shape",
            {"declared_sweep": {"samples": samples, "widths": widths}, "missing_widths": missing,
             "claim": trip["scores"].get("claim")})

    below_n = max(below)
    above_n = min(above)
    under_risk = by_w[min(widths)]
    tail_risk = by_w[max(widths)]
    peak_risk = max(by_w[below_n], by_w[above_n])
    recomputed = (peak_risk > under_risk) and (tail_risk < peak_risk)
    scored = (trip["scores"]["scores"]["recovery"] or {}).get("qualified")

    readings.append(reading("under.risk", "production_reading", "sign", under_risk, "> 0",
                            "the under-parameterized end of the declared sweep carries a "
                            "positive excess-risk reading",
                            MET if under_risk > 0.0 else VIOLATED))
    readings.append(reading("peak.risk", "production_reading", "sign", peak_risk, "> 0",
                            "the widths straddling the declared sample count carry a positive "
                            "excess-risk reading",
                            MET if peak_risk > 0.0 else VIOLATED))
    readings.append(reading("tail.risk", "production_reading", "sign", tail_risk, "> 0",
                            "the widest over-parameterized width carries a positive "
                            "excess-risk reading",
                            MET if tail_risk > 0.0 else VIOLATED))
    readings.append(reading("peak.above_under", "production_reading", "sign", peak_risk,
                            "> under",
                            "the peak window reading must be strictly above the "
                            "under-parameterized end",
                            MET if peak_risk > under_risk else VIOLATED))
    readings.append(reading("peak.above_tail", "production_reading", "sign", peak_risk,
                            "> tail",
                            "the peak window reading must be strictly above the widest "
                            "over-parameterized reading",
                            MET if peak_risk > tail_risk else VIOLATED))
    if scored is None:
        readings.append(reading("differential.scored_verdict", "independent_reference",
                                "exact_rational", None, str(int(recomputed)),
                                "the scored positive verdict must equal the ordering recomputed "
                                "from the emitted curve", UNMEASURABLE,
                                reason="the score carries no positive verdict"))
    else:
        readings.append(reading("differential.scored_verdict", "independent_reference",
                                "exact_rational", str(int(bool(scored))), str(int(recomputed)),
                                "the scored positive verdict must equal the ordering recomputed "
                                "from the emitted curve",
                                MET if bool(scored) == recomputed else VIOLATED))
    return obligation(
        CLAIM, "atlas_runtime/specimens/papers/dl_theory.py:run_g3_1_triplet",
        "measurement_identity", readings, COMMAND % "g3_1_double_descent_shape",
        {"declared_sweep": {"samples": samples, "widths": widths, "below_n": below_n,
                            "above_n": above_n},
         "curve": [{"width": width, "empirical_excess_risk": by_w[width]} for width in widths],
         "recomputed_shape": recomputed, "claim": trip["scores"].get("claim")})


CLAIMS = (g3_1_double_descent_shape,)
