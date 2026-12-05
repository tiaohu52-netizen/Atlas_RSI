"""RSI acceptance-rule calibration on independently labeled specimens — exhaustive grid.

The circularity problem: historical calibration examples were accepted BY the rule under
test, so measuring the rule's accuracy on them is circular. This module breaks the circle
by construction: scenarios are generated with INDEPENDENT harm labels (defined by the
generative model, never by the rule), the rule is then applied to the observable proxies
(drift, gap, validation gain), and error rates are computed exactly by exhaustive
enumeration — no sampling noise.

The veto predicate is replicated bit-exactly from atlas_runtime/loop_recalibrate.py:
    veto iff calibration.max_final_drift > config.max_final_drift
        or calibration.first_gap > seed_guard.first_gap
survivors compete on validation.

Honest layering: this calibrates the rule LOGIC under a controlled proxy-harm joint
structure. Whether real-model proxies correlate with harm the way the generative model
assumes is the separately-stated empirical remainder.
"""

from fractions import Fraction


def vetoed(calibration, seed_guard, max_final_drift):
    """The exact guard-veto predicate from loop_recalibrate.rescale."""
    return (calibration["max_final_drift"] > max_final_drift
            or calibration["first_gap"] > seed_guard["first_gap"])


def scenario_grid(drift_levels, gap_levels, harm_threshold, drift_harm_slope,
                  unmeasured_levels=None):
    """Exhaustive scenario enumeration. Harm model: true harm increases with drift
    (proxy quality control — slope near 1 means drift is a good proxy), with harm
    defined independently of the rule. An edit is HARMFUL iff harm > harm_threshold,
    BENEFICIAL otherwise (validation gain held positive across the grid — the rule's
    competition layer is not what is being calibrated here).

    unmeasured_levels: harm contribution on an axis the rule never measures. This is
    the decisive structural variable — when harm has causes outside the measured proxy
    set (drift, gap), false accepts become structurally unavoidable; when all harm
    causes are inside the proxy set, the veto geometry can capture them."""
    scenarios = []
    for di, drift in enumerate(drift_levels):
        for gi, gap in enumerate(gap_levels):
            for ui, unmeasured in enumerate(unmeasured_levels or [Fraction(0)]):
                harm = drift_harm_slope * drift + Fraction(gi, len(gap_levels) * 4) + unmeasured
                scenarios.append({
                    "drift": drift, "gap": gap, "unmeasured": unmeasured, "harm": harm,
                    "harmful": harm > harm_threshold,
                    "calibration": {"max_final_drift": drift, "first_gap": gap},
                })
    return scenarios


def calibration_report(scenarios, seed_guard, max_final_drift):
    """Exact error rates over the exhaustive grid."""
    false_accept = []   # harmful but not vetoed
    false_reject = []   # beneficial but vetoed
    true_accept = []
    true_reject = []
    for s in scenarios:
        v = vetoed(s["calibration"], seed_guard, max_final_drift)
        if s["harmful"] and not v:
            false_accept.append(s)
        elif not s["harmful"] and v:
            false_reject.append(s)
        elif s["harmful"]:
            true_reject.append(s)
        else:
            true_accept.append(s)
    n = len(scenarios)
    return {
        "total": n,
        "false_accept_rate": Fraction(len(false_accept), n),
        "false_reject_rate": Fraction(len(false_reject), n),
        "true_accept_rate": Fraction(len(true_accept), n),
        "true_reject_rate": Fraction(len(true_reject), n),
        "counts": {"fa": len(false_accept), "fr": len(false_reject),
                   "ta": len(true_accept), "tr": len(true_reject)},
        "labels_independent": True,
        "semantics": "labels defined by generative harm model, never by the rule — circularity broken",
    }
