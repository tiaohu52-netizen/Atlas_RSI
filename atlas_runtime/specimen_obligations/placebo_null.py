"""Obligations for the placebo-axis claims of the specimen papers.

Each function returns one explanation obligation.  The readings come from the shipped
pipeline; the expectation is either the exact rational the declaration implies or a
recomputation from the declaration the pipeline itself passed in, so a wrong summary
cannot hide behind a wrong instrument.
"""

from __future__ import annotations

import math
from fractions import Fraction

from ..specimens import instrument_check
from ..specimens.papers import pipelines
from .calls import recorded, request_declaring
from .ledger import MET, UNMEASURABLE, VIOLATED, exact, obligation, reading

COMMAND = ("python -c \"import atlas_runtime.specimen_obligations as so; so.emit('%s')\"")

CLAIM_GATE = "specimen.f3.placebo_axis.structural_zero"
CLAIM_G4_4 = "specimens.g4_4.placebo_axis.exact_zero"
CLAIM_G4_1 = "specimens.g4_1.placebo_axis.resolution_bounded"
CLAIM_G6_5 = "specimens.g6_5.placebo_axis.resolution_bounded"


def declared_axis_effect(standard, axis):
    """The effect the declaration gives one axis: coefficients of the terms it appears in."""
    total = Fraction(0)
    for term in standard["construction"]["multilinear"]["terms"]:
        if axis in term["axes"]:
            total += Fraction(term["coefficient"][0])
    return total


def _number(value):
    """A finite float, or None when the reading is not a number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(float(value)):
        return None
    return float(value)


def _kind_reading(quantity, observed, expected, rule):
    if observed is None:
        return reading(quantity, "production_reading", "declared_kind", None, expected, rule,
                       UNMEASURABLE, reason="the pipeline declared no %s" % quantity)
    return reading(quantity, "production_reading", "declared_kind", observed, expected,
                   rule, MET if observed == expected else VIOLATED)


def _dead_reference(raw, indices):
    """Peak squared norm over the declared dead columns, from the returned per-feature row."""
    norms = raw.get("feature_norm_sq")
    if not isinstance(norms, list) or not indices:
        return None
    if any(type(index) is not int for index in indices):
        return None
    values = []
    for index in indices:
        if not 0 <= index < len(norms):
            return None
        values.append(norms[index])
    peak = values[0]
    for value in values[1:]:
        if value > peak:
            peak = value
    return peak


def _nuisance_reference(h_rows, h_erased, column):
    """Peak absolute displacement of the nuisance column, from the captured input."""
    if not isinstance(h_rows, list) or not isinstance(h_erased, list):
        return None
    if not h_rows or len(h_rows) != len(h_erased):
        return None
    peak = None
    for original, erased in zip(h_rows, h_erased):
        shift = abs(erased[column] - original[column])
        if peak is None or shift > peak:
            peak = shift
    return peak


def _bounded_readings(prefix, fp, reference, reference_quantity, reference_rule):
    """Judgments shared by a resolution-bounded (V3) placebo axis."""
    magnitude = _number(fp.get("observed_effect"))
    bound = _number(fp.get("tolerance"))
    source = fp.get("tolerance_source")
    readings = [
        _kind_reading(prefix + ".placebo_kind", fp.get("placebo_kind"), "V3",
                      "the claim declares a resolution-bounded axis"),
        _kind_reading(prefix + ".comparison", fp.get("comparison"), "resolution_bounded",
                      "a resolution-bounded axis is compared against its declared resolution"),
    ]
    if bound is None:
        readings.append(reading(prefix + ".tolerance", "production_reading",
                                "declared_resolution", fp.get("tolerance"), None,
                                "a resolution-bounded axis declares a finite positive resolution",
                                UNMEASURABLE,
                                reason="the declared tolerance is not a finite number"))
    else:
        readings.append(reading(prefix + ".tolerance", "production_reading",
                                "declared_resolution", bound, "> 0",
                                "a resolution-bounded axis declares a finite positive resolution",
                                MET if bound > 0.0 else VIOLATED,
                                tolerance=bound, tolerance_source=source))
    readings.append(reading(prefix + ".tolerance_source", "production_reading",
                            "declared_resolution", str(source or "").strip(), "non-empty",
                            "the declared resolution must name where it comes from",
                            MET if str(source or "").strip() else VIOLATED,
                            tolerance=bound, tolerance_source=source))
    if magnitude is None or bound is None:
        readings.append(reading(prefix + ".observed_effect", "production_reading", "sign",
                                fp.get("observed_effect"), "strictly nonzero",
                                "a resolution-bounded axis carries a non-null residue; an exact "
                                "zero would make the structural-zero label the correct one",
                                UNMEASURABLE,
                                reason="the placebo reading is not a finite number"))
        readings.append(reading(prefix + ".observed_effect_within_resolution",
                                "production_reading", "declared_resolution",
                                fp.get("observed_effect"), fp.get("tolerance"),
                                "the reading must lie inside the resolution the axis declares",
                                UNMEASURABLE,
                                reason="the placebo reading or its resolution is not a finite number"))
    else:
        readings.append(reading(prefix + ".observed_effect", "production_reading", "sign",
                                magnitude, "strictly nonzero",
                                "a resolution-bounded axis carries a non-null residue; an exact "
                                "zero would make the structural-zero label the correct one",
                                MET if magnitude != 0.0 else VIOLATED))
        readings.append(reading(prefix + ".observed_effect_within_resolution",
                                "production_reading", "declared_resolution",
                                abs(magnitude), bound,
                                "the reading must lie inside the resolution the axis declares",
                                MET if abs(magnitude) <= bound else VIOLATED,
                                tolerance=bound, tolerance_source=source))
    if magnitude is None or _number(reference) is None:
        readings.append(reading(reference_quantity, "independent_reference", "bit_exact_float",
                                reference, None, reference_rule, UNMEASURABLE,
                                reason="the reading or its recomputation is not a finite number"))
    else:
        readings.append(reading(reference_quantity, "independent_reference", "bit_exact_float",
                                magnitude, _number(reference), reference_rule,
                                MET if magnitude == _number(reference) else VIOLATED))
    return readings


def gate_oracle_placebo_zero():
    """The inert axis of the F3 multilinear standard has exactly zero effect."""
    report = instrument_check.run_gate()
    receipt = instrument_check.certificate(report)
    standard = instrument_check.build_standard()
    expected = declared_axis_effect(standard, "z")
    rows = [row for row in report["placebo"]
            if row.get("question") == "oracle.placebo_effect"]
    observed_text = rows[0].get("observed") if rows else None
    observed = exact(observed_text)
    receipt_readings = receipt.get("placebo_readings") or {}
    readings = [
        reading("instrument_certificate.verdict", "production_reading", "receipt_admissibility",
                receipt.get("verdict"), "pass",
                "a gate receipt is admissible only when the gate itself passed",
                MET if receipt.get("verdict") == "pass" else VIOLATED),
        reading("instrument_certificate.placebo_readings", "production_reading",
                "receipt_admissibility", sorted(set(receipt_readings.values())), ["0"],
                "every placebo reading the receipt carries must be exactly zero",
                MET if set(receipt_readings.values()) == {"0"} else VIOLATED)
    ]
    if observed is None:
        readings.append(reading("oracle.placebo_effect", "independent_reference",
                                "exact_rational", observed_text, str(expected),
                                "an exact-null axis declares no tolerance and is compared exactly",
                                UNMEASURABLE,
                                reason="the gate placebo reading is not an exact rational"))
    else:
        readings.append(reading("oracle.placebo_effect", "independent_reference",
                                "exact_rational", str(observed), str(expected),
                                "the effect of an axis is the sum of the declared coefficients of "
                                "its terms; an axis in no term sums to the exact rational zero",
                                MET if observed == expected else VIOLATED))
    return obligation(
        CLAIM_GATE, "atlas_runtime/specimens/instrument_check.py:run_gate",
        "measurement_identity", readings, COMMAND % "gate_oracle_placebo_zero",
        {"declared_terms": standard["construction"]["multilinear"]["terms"],
         "truth_digest": receipt.get("truth_digest"),
         "placebo_questions": sorted(row.get("question") for row in report["placebo"])})


def g4_4_exact_zero_count():
    """The G4.4 structural-zero axis reads an exact integer zero, with no tolerance."""
    trip = pipelines.TRIPLET_DISPATCH["G4.4"]()
    fp = trip["scores"]["scores"]["false_positive"]
    raw = trip["cases"]["placebo"]
    observed = fp.get("observed_effect")
    columns = raw.get("outlier_columns")
    count = len(columns) if isinstance(columns, list) else None
    value = exact(observed)
    readings = [
        _kind_reading("false_positive.placebo_kind", fp.get("placebo_kind"), "V1",
                      "the claim declares a structural-zero axis"),
        _kind_reading("false_positive.comparison", fp.get("comparison"), "exact_rational",
                      "a structural-zero axis is compared exactly, never against a threshold"),
        reading("false_positive.tolerance", "production_reading", "declared_tolerance",
                fp.get("tolerance"), None,
                "an exact-null axis declares no tolerance at all",
                MET if fp.get("tolerance") is None else VIOLATED),
    ]
    if value is None:
        readings.append(reading("false_positive.observed_effect", "production_reading",
                                "exact_rational", observed, "0",
                                "a structural-zero axis reads the exact rational zero",
                                UNMEASURABLE,
                                reason="the scored placebo reading is not an exact rational"))
    else:
        readings.append(reading("false_positive.observed_effect", "production_reading",
                                "exact_rational", str(value), "0",
                                "a structural-zero axis reads the exact rational zero",
                                MET if value == 0 else VIOLATED))
    if count is None or value is None:
        readings.append(reading("differential.placebo_effect_vs_raw_count",
                                "independent_reference", "exact_rational",
                                None if value is None else str(value), None,
                                "the scored effect must be the length of the raw outlier "
                                "column list the instrument reported",
                                UNMEASURABLE,
                                reason="the raw placebo report carries no outlier column list"))
    else:
        expected_count = Fraction(count)
        readings.append(reading("differential.placebo_effect_vs_raw_count",
                                "independent_reference", "exact_rational",
                                str(value), str(expected_count),
                                "the scored effect must be the length of the raw outlier "
                                "column list the instrument reported",
                                MET if value == expected_count else VIOLATED))
    return obligation(
        CLAIM_G4_4, "atlas_runtime/specimens/papers/llm_mechanisms.py:run_g4_4_triplet",
        "measurement_identity", readings, COMMAND % "g4_4_exact_zero_count",
        {"raw_outlier_columns": columns, "claim": trip["scores"].get("claim")})


#: The shipped dispatch table, captured once: a recorded call must reach the module that
#: defines the runner even when the live table is replaced for a negative control.
_RUNNERS = dict(pipelines.TRIPLET_DISPATCH)


def _reporting_module(claim_id):
    """The module that defines the shipped runner, so a recorded call sees its call site."""
    import importlib

    return importlib.import_module(_RUNNERS[claim_id].__module__)


def g4_1_resolution_bounded():
    """The G4.1 dead-feature residue is nonzero and inside its declared resolution."""
    calls = []
    with recorded(_reporting_module("G4.1"), "superposition", calls):
        trip = pipelines.TRIPLET_DISPATCH["G4.1"]()
    fp = trip["scores"]["scores"]["false_positive"]
    raw = trip["cases"]["placebo"]
    request = request_declaring(calls, "dead_features")
    indices = request.get("dead_features") if request else None
    reference = _dead_reference(raw, indices) if isinstance(indices, list) else None
    readings = _bounded_readings(
        "g4_1.false_positive", fp, reference,
        "differential.observed_effect_vs_raw_dead_norms",
        "the scored effect must be the peak squared norm over the declared dead columns "
        "of the per-feature row the instrument returned")
    return obligation(
        CLAIM_G4_1, "atlas_runtime/specimens/papers/llm_geometry.py:run_g4_1_triplet",
        "measurement_identity", readings, COMMAND % "g4_1_resolution_bounded",
        {"declared_dead_features": indices,
         "feature_norm_sq": raw.get("feature_norm_sq"),
         "raw_dead_max_norm_sq": raw.get("dead_max_norm_sq"),
         "claim": trip["scores"].get("claim")})


def g6_5_resolution_bounded():
    """The G6.5 nuisance coordinate stays at the float floor, inside its declared resolution."""
    calls = []
    with recorded(_reporting_module("G6.5"), "leace_erasure", calls):
        trip = pipelines.TRIPLET_DISPATCH["G6.5"]()
    fp = trip["scores"]["scores"]["false_positive"]
    raw = trip["cases"]["pos"]
    request = request_declaring(calls, "nuisance_col")
    column = request.get("nuisance_col") if request else None
    h_rows = request.get("H") if request else None
    h_erased = raw.get("H_erased")
    reference = None
    if isinstance(column, int) and isinstance(h_rows, list):
        reference = _nuisance_reference(h_rows, h_erased, column)
    readings = _bounded_readings(
        "g6_5.false_positive", fp, reference,
        "differential.observed_effect_vs_raw_columns",
        "the scored shift must be the peak absolute displacement of the nuisance column "
        "between the captured input and the erasure output")
    return obligation(
        CLAIM_G6_5, "atlas_runtime/posttrain_norm_erasure_leace.py:run_g6_5_triplet",
        "measurement_identity", readings, COMMAND % "g6_5_resolution_bounded",
        {"declared_nuisance_col": column,
         "raw_nuisance_coord_shift": raw.get("nuisance_coord_shift"),
         "claim": trip["scores"].get("claim")})


CLAIMS = (gate_oracle_placebo_zero, g4_4_exact_zero_count, g4_1_resolution_bounded,
          g6_5_resolution_bounded)
