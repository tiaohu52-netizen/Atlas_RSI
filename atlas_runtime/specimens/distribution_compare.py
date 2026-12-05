from __future__ import annotations

from typing import List, Optional

import numpy as np
from scipy import stats

from .evidence_levels import propose, tag


#: A Kolmogorov-Smirnov test and an energy distance need at least two
#: observations per repetition; below that the statistics do not exist.
MIN_SAMPLES_PER_DISTRIBUTION_TEST = 2

#: Named reasons published next to a reading that could not be measured, so a
#: consumer never has to guess whether a number is a measurement or a
#: placeholder.
REASON_EMPTY_REPETITION = "empty_repetition_carries_no_measurable_difference"
REASON_INSUFFICIENT_SAMPLES = "insufficient_samples_for_distribution_test"
REASON_NO_REPETITION_PAIR = "no_repetition_pair_to_compare"
REASON_NO_MEASURED_STEP = "no_step_carried_a_measurable_distribution_test"


def _measurable(sample, other):
    """Whether two samples can carry a distribution test at all.

    A KS test and an energy distance need two observations per repetition.
    """
    return (sample.size >= MIN_SAMPLES_PER_DISTRIBUTION_TEST
            and other.size >= MIN_SAMPLES_PER_DISTRIBUTION_TEST)


def _energy(left, right):
    """Energy distance of two samples, or None when it is not measurable."""
    if (left.size < MIN_SAMPLES_PER_DISTRIBUTION_TEST
            or right.size < MIN_SAMPLES_PER_DISTRIBUTION_TEST):
        # Not a zero distance: the statistic does not exist for samples this
        # small.  The caller publishes the missing state, never a zero.
        return None
    return float(stats.energy_distance(left, right))


def compare_distributions(repetitions, alpha=0.01, tolerance=1e-9):
    arrays = [np.asarray(item, dtype=float) for item in repetitions]
    if len(arrays) < 2:
        raise ValueError("distribution comparison needs at least two repetitions")
    shapes = {array.shape for array in arrays}
    if len(shapes) != 1:
        raise ValueError("repetitions must share one shape")
    base = arrays[0]
    bitwise = all(np.array_equal(base, array) for array in arrays[1:])

    # The largest absolute difference between repetitions is a measurement.
    # An empty repetition carries no measurement at all, so the difference is
    # undefined: it is published as a named missing state, never as a zero
    # difference.
    if any(array.size == 0 for array in arrays):
        max_diff: Optional[float] = None
        max_diff_reason: Optional[str] = REASON_EMPTY_REPETITION
    else:
        pairwise_diffs = [float(np.max(np.abs(array - base))) for array in arrays[1:]]
        if pairwise_diffs:
            max_diff = max(pairwise_diffs)
            max_diff_reason = None
        else:
            max_diff = None
            max_diff_reason = REASON_NO_REPETITION_PAIR

    steps = int(base.shape[0]) if base.ndim else 1
    per_step: List[dict] = []
    pvalues: List[float] = []
    for step in range(steps):
        samples = [array[step].ravel() if array.ndim > 1 else array[step:step + 1].ravel()
                   for array in arrays]
        pair_ks: List[float] = []
        pair_p: List[float] = []
        pair_energy: List[float] = []
        for other in samples[1:]:
            measured_energy = None
            if _measurable(samples[0], other):
                measured_energy = _energy(samples[0], other)
            if measured_energy is None:
                # A pair that is too small to measure carries no reading: the
                # KS statistic, its p-value and the energy distance do not
                # exist for it, and no value is published for it.
                continue
            result = stats.ks_2samp(samples[0], other)
            pair_ks.append(float(result.statistic))
            pair_p.append(float(result.pvalue))
            pair_energy.append(measured_energy)
        if len(pair_ks) == len(samples) - 1:
            ks_statistic: Optional[float] = max(pair_ks)
            ks_pvalue: Optional[float] = min(pair_p)
            energy: Optional[float] = max(pair_energy)
            step_reason: Optional[str] = None
        else:
            ks_statistic = None
            ks_pvalue = None
            energy = None
            step_reason = REASON_INSUFFICIENT_SAMPLES
        if ks_pvalue is not None:
            pvalues.append(ks_pvalue)
        per_step.append({
            "step": step,
            "bitwise_identical": all(np.array_equal(samples[0], other) for other in samples[1:]),
            "ks_statistic": ks_statistic,
            "ks_pvalue": ks_pvalue,
            "energy_distance": energy,
            "across_repetition_std": float(np.std(np.stack(samples), axis=0).mean()),
            "status": "measured" if step_reason is None else "undetermined",
            "reason": step_reason,
        })

    # The corrected p-value only exists when every step carried a measured
    # distribution test.  One unmeasured step leaves the whole comparison
    # undecided instead of silently dropping that step from the correction.
    if per_step and len(pvalues) == len(per_step):
        corrected: Optional[float] = min(1.0, min(pvalues) * steps)
        corrected_reason: Optional[str] = None
    elif per_step:
        corrected = None
        corrected_reason = next(step["reason"] for step in per_step if step["reason"])
    else:
        corrected = None
        corrected_reason = REASON_NO_MEASURED_STEP

    if max_diff is None:
        verdict = "undetermined"
    elif bitwise:
        verdict = "reproducible"
    elif max_diff <= tolerance:
        verdict = "numerical_spread"
    elif corrected is not None and corrected <= alpha:
        verdict = "stochastic_spread"
    else:
        verdict = "undetermined"
    payload = {
        "repetitions": len(arrays),
        "shape": list(base.shape),
        "bitwise_identical": bitwise,
        "max_abs_diff": max_diff,
        "max_abs_diff_reason": max_diff_reason,
        "corrected_pvalue": corrected,
        "corrected_pvalue_reason": corrected_reason,
        "per_step": per_step,
        "verdict": verdict,
    }
    evidence = tag("P4", payload, {"instrument": "distribution_compare", "repetitions": len(arrays)})
    return {
        "format": "atlas-distribution-compare-v1",
        "evidence_level": "P4",
        "verdict": verdict,
        "bitwise_identical": bitwise,
        "max_abs_diff": max_diff,
        "max_abs_diff_reason": max_diff_reason,
        "corrected_pvalue": corrected,
        "corrected_pvalue_reason": corrected_reason,
        "per_step": per_step,
        "evidence": evidence,
        "proposal": propose(evidence, "distribution-level comparison"),
    }
