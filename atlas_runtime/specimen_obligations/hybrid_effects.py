"""Obligations for the hybrid micro-transformer specimen claims.

Three claims are carried here: routing balance (judged against the pipeline's own
collapse criterion and against a recomputation from the raw expert counts), the
preference-margin gain of the alignment stage (judged against its zero-step control), and
the head concentration of a heavy-tailed stream (judged against the population value the
declaration implies, at the sampling resolution of the declared sample count).
"""

from __future__ import annotations

import math
import sys

from .. import transformer_hybrid_certify as certify
from .. import transformer_hybrid_studies as studies
from .ledger import MET, UNMEASURABLE, VIOLATED, obligation, reading

COMMAND = ("python -c \"import atlas_runtime.specimen_obligations as so; "
           "so.emit('%s')\"")

CLAIM_MOE = "specimens.transformer_hybrid.moe_routing_balance"
CLAIM_DPO = "specimens.transformer_hybrid.dpo_margin_gain"
CLAIM_ZIPF = "specimens.transformer_hybrid.zipf_head_concentration"

#: The sampling resolution of the concentration estimate is declared as this many
#: standard errors of the two-proportion difference at the declared sample count.
SIGMA_MULTIPLE = 2.0


def _finite(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(float(value)):
        return None
    return float(value)


def _balanced_request():
    return {"config": {"moe_num_experts": 4, "moe_top_k": 2, "moe_capacity": 20},
            "prompt_tokens": [0, 1, 2, 3]}


def _overflow_request():
    return {"config": {"moe_num_experts": 4, "moe_top_k": 2, "moe_capacity": 1},
            "prompt_tokens": [0, 1, 2, 3, 4], "max_dropped_routes": 0}


def _entropy(counts):
    """Normalised entropy of a load vector, recomputed from the raw counts."""
    import torch

    total = float(sum(counts))
    probs = torch.tensor([float(count) for count in counts], dtype=torch.float64) / total
    terms = -(probs * probs.log())
    values = terms.tolist()
    entropy = 0.0
    for value in values:
        entropy += value
    return entropy


def _log(value):
    import torch

    return float(torch.tensor(float(value), dtype=torch.float64).log())


def _divide(value, count):
    import torch

    return float((torch.tensor([float(value)], dtype=torch.float64) / float(count))[0])


def moe_routing_balance():
    """A four-expert top-two router at roomy capacity is balanced; a tight one is convicted."""
    balanced = certify.moe_route_audit(_balanced_request())
    overflow = certify.moe_route_audit(_overflow_request())
    counts = balanced.get("expert_counts")
    observed = _finite(balanced.get("normalized_load_entropy"))
    reference = _entropy(counts) if isinstance(counts, list) and counts else None
    ceiling = _log(len(counts)) if isinstance(counts, list) and counts else None
    readings = [
        reading("balanced.status", "production_reading", "declared_criterion",
                balanced.get("status"), "ready",
                "the pipeline's own load-balance criterion must hold on the declared specimen",
                MET if balanced.get("status") == "ready" else VIOLATED),
        reading("balanced.dropped_routes", "production_reading", "declared_criterion",
                balanced.get("dropped_routes"), 0,
                "a balanced router drops no route at roomy capacity",
                MET if balanced.get("dropped_routes") == 0 else VIOLATED),
        reading("overflow.status", "production_reading", "declared_criterion",
                overflow.get("status"), "rejected",
                "a capacity-one router must be convicted under the same criterion",
                MET if overflow.get("status") == "rejected" else VIOLATED),
        reading("overflow.dropped_routes", "production_reading", "sign",
                overflow.get("dropped_routes"), "> 0",
                "the conviction of the tight router is carried by the dropped routes it reports",
                MET if overflow.get("dropped_routes") is not None and overflow["dropped_routes"] > 0 else (UNMEASURABLE if overflow.get("dropped_routes") is None else VIOLATED)),
    ]
    if observed is None or reference is None or ceiling is None:
        readings.append(reading("differential.normalized_load_entropy", "independent_reference",
                                "bit_exact_float", observed, reference,
                                "the reported normalised entropy must be the entropy of the raw "
                                "expert counts divided by the maximum for that expert count",
                                UNMEASURABLE,
                                reason="the raw expert counts or the reported entropy are unusable"))
    else:
        expected = _divide(reference, ceiling)
        tolerance = abs(expected) * sys.float_info.epsilon * 16
        readings.append(reading("differential.normalized_load_entropy", "independent_reference",
                                "bit_exact_float", observed, expected,
                                "the reported normalised entropy must be the entropy of the raw "
                                "expert counts divided by the maximum for that expert count",
                                MET if abs(observed - expected) <= tolerance else VIOLATED,
                                tolerance=tolerance,
                                tolerance_source="a small multiple of the float64 rounding of the "
                                                 "recomputed entropy"))
    return obligation(
        CLAIM_MOE, "atlas_runtime/transformer_hybrid_certify.py:moe_route_audit",
        "measurement_identity", readings, COMMAND % "moe_routing_balance",
        {"balanced": balanced, "overflow": overflow, "recomputed_entropy": reference})


def dpo_margin_gain():
    """The alignment stage raises the margin it optimises, measured against a zero-step control."""
    treated = studies.lifecycle_study({"sft_steps": 6, "dpo_steps": 5})
    control = studies.lifecycle_study({"sft_steps": 6, "dpo_steps": 0})
    treated_gain = _finite(treated["stages"]["dpo"].get("mean_preference_margin_gain"))
    control_gain = _finite(control["stages"]["dpo"].get("mean_preference_margin_gain"))
    readings = []
    if control_gain is None or treated_gain is None:
        readings.append(reading("control.mean_preference_margin_gain", "independent_reference",
                                "exact_zero", control_gain, 0.0,
                                "a zero-step alignment control runs the reference snapshot "
                                "itself, so its margin gain is exactly zero",
                                UNMEASURABLE, reason="the control or treated gain is not a number"))
    else:
        readings.append(reading("control.mean_preference_margin_gain", "independent_reference",
                                "exact_zero", control_gain, 0.0,
                                "a zero-step alignment control runs the reference snapshot "
                                "itself, so its margin gain is exactly zero",
                                MET if control_gain == 0.0 else VIOLATED))
        readings.append(reading("treated.mean_preference_margin_gain", "production_reading",
                                "sign", treated_gain, "> control",
                                "the aligned specimen must raise the margin above its own "
                                "zero-step control",
                                MET if treated_gain > control_gain else VIOLATED))
        readings.append(reading("treated.gain_above_control", "production_reading", "sign",
                                treated_gain - control_gain, "> 0",
                                "the difference between the aligned and the unaligned stage is "
                                "the gain the alignment step is credited with",
                                MET if treated_gain - control_gain > 0.0 else VIOLATED))
    return obligation(
        CLAIM_DPO, "atlas_runtime/transformer_hybrid_studies.py:lifecycle_study",
        "measurement_identity", readings, COMMAND % "dpo_margin_gain",
        {"treated_gain": treated_gain, "control_gain": control_gain,
         "treated_revisions": treated.get("specimen_revisions"),
         "control_revisions": control.get("specimen_revisions")})


def _zipf_declaration():
    return {"zipf_exponent": 1.6, "num_sequences": 40, "vocab": 24, "head": 3}


def _population_head(exponent, vocab, head):
    """Total weight, and the weight of the declared head set, of the Zipf law."""
    weights = [math.pow(float(rank + 1), -exponent) for rank in range(vocab)]
    total = 0.0
    for weight in weights:
        total += weight
    head_total = 0.0
    for weight in weights[:head]:
        head_total += weight
    return head_total, total


def zipf_head_concentration():
    """A heavier tail concentrates the head, judged against the population law it samples."""
    declaration = _zipf_declaration()
    probe = studies.zipf_surface_probe(
        {"zipf_exponent": declaration["zipf_exponent"],
         "num_sequences": declaration["num_sequences"]})
    delta = _finite(probe.get("head_concentration_delta"))
    head_zipf = _finite((probe.get("zipf") or {}).get("head_fraction"))
    head_uniform = _finite((probe.get("uniform") or {}).get("head_fraction"))
    head_total, total = _population_head(declaration["zipf_exponent"], declaration["vocab"],
                                         declaration["head"])
    head = declaration["head"]
    readings = [
        reading("probe.status", "production_reading", "declared_criterion",
                probe.get("status"), "ready", "the probe must run to completion",
                MET if probe.get("status") == "ready" else VIOLATED),
    ]
    if delta is None or head_zipf is None or head_uniform is None:
        readings.append(reading("differential.head_concentration_delta",
                                "independent_reference", "bit_exact_float", delta, None,
                                "the reported delta must be the difference of the two head "
                                "fractions the probe reports", UNMEASURABLE,
                                reason="the probe did not report usable head fractions"))
        readings.append(reading("population.head_concentration_delta",
                                "independent_reference", "declared_resolution", None,
                                None, "the sampled delta must cover the population delta of the "
                                "declared law", UNMEASURABLE,
                                reason="the probe did not report a usable concentration delta"))
        return obligation(
            CLAIM_ZIPF, "atlas_runtime/transformer_hybrid_studies.py:zipf_surface_probe",
            "measurement_identity", readings, COMMAND % "zipf_head_concentration",
            {"declaration": declaration, "probe": probe})
    readings.append(reading("differential.head_concentration_delta", "independent_reference",
                            "bit_exact_float", delta, head_zipf - head_uniform,
                            "the reported delta must be the difference of the two head "
                            "fractions the probe reports",
                            MET if delta == head_zipf - head_uniform else VIOLATED))
    population = _divide(head_total, total) - _divide(float(head), float(declaration["vocab"]))
    variance = head_zipf * (1.0 - head_zipf) + head_uniform * (1.0 - head_uniform)
    standard_error = math.sqrt(_divide(variance, declaration["num_sequences"]))
    bound = SIGMA_MULTIPLE * standard_error
    readings.append(reading("population.head_concentration_delta", "independent_reference",
                            "declared_resolution", delta, population,
                            "the sampled delta must cover, at the declared sampling resolution, "
                            "the population delta the declared law and head set imply",
                            MET if abs(delta - population) <= bound else VIOLATED,
                            tolerance=bound,
                            tolerance_source="%s standard errors of the two-proportion "
                                             "difference at the declared sample count"
                                             % SIGMA_MULTIPLE))
    readings.append(reading("population.delta_is_strictly_positive", "independent_reference",
                            "sign", population, "> 0",
                            "a heavy-tailed law puts more mass on the declared head set than the "
                            "uniform law does", MET if population > 0.0 else VIOLATED,
                            tolerance=bound, tolerance_source="the population law of the "
                                                              "declaration"))
    return obligation(
        CLAIM_ZIPF, "atlas_runtime/transformer_hybrid_studies.py:zipf_surface_probe",
        "measurement_identity", readings, COMMAND % "zipf_head_concentration",
        {"declaration": declaration, "probe": probe, "population": population,
         "sampling_resolution": bound})


CLAIMS = (moe_routing_balance, dpo_margin_gain, zipf_head_concentration)
