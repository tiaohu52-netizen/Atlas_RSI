from __future__ import annotations

import numpy as np
from scipy import stats

from .evidence_levels import propose, tag


def _energy(left, right):
    if left.size < 2 or right.size < 2:
        return 0.0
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
    max_diff = max((float(np.max(np.abs(array - base))) for array in arrays[1:]), default=0.0)
    steps = int(base.shape[0]) if base.ndim else 1
    per_step = []
    pvalues = []
    for step in range(steps):
        samples = [array[step].ravel() if array.ndim > 1 else array[step:step + 1].ravel()
                   for array in arrays]
        pairs = []
        for other in samples[1:]:
            if samples[0].size >= 2 and other.size >= 2:
                result = stats.ks_2samp(samples[0], other)
                pairs.append((float(result.statistic), float(result.pvalue)))
            else:
                pairs.append((0.0, 1.0))
        ks_statistic = max((item[0] for item in pairs), default=0.0)
        ks_pvalue = min((item[1] for item in pairs), default=1.0)
        energy = max((_energy(samples[0], other) for other in samples[1:]), default=0.0)
        pvalues.append(ks_pvalue)
        per_step.append({
            "step": step,
            "bitwise_identical": all(np.array_equal(samples[0], other) for other in samples[1:]),
            "ks_statistic": ks_statistic,
            "ks_pvalue": ks_pvalue,
            "energy_distance": energy,
            "across_repetition_std": float(np.std(np.stack(samples), axis=0).mean()),
        })
    corrected = min(1.0, min(pvalues) * steps) if pvalues else 1.0
    if bitwise:
        verdict = "reproducible"
    elif max_diff <= tolerance:
        verdict = "numerical_spread"
    elif corrected <= alpha:
        verdict = "stochastic_spread"
    else:
        verdict = "undetermined"
    payload = {
        "repetitions": len(arrays),
        "shape": list(base.shape),
        "bitwise_identical": bitwise,
        "max_abs_diff": max_diff,
        "corrected_pvalue": corrected,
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
        "corrected_pvalue": corrected,
        "per_step": per_step,
        "evidence": evidence,
        "proposal": propose(evidence, "distribution-level comparison"),
    }