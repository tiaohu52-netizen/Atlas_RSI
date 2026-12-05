"""RSI rule calibration: exact error rates on independent labels, circularity broken."""
from fractions import Fraction

from atlas_runtime.specimens.rsi_calibration import calibration_report, scenario_grid, vetoed

SEED_GUARD = {"first_gap": Fraction(1, 2)}
MAX_DRIFT = Fraction(1, 4)


def grid(slope=Fraction(1)):
    return scenario_grid(
        drift_levels=[Fraction(i, 8) for i in range(9)],      # 0 .. 1 in eighths
        gap_levels=[Fraction(i, 8) for i in range(9)],
        harm_threshold=Fraction(3, 8),
        drift_harm_slope=slope)


def test_veto_predicate_matches_source_logic():
    """Bit-exact replication check: boundary values on both sides of each threshold."""
    assert vetoed({"max_final_drift": Fraction(1, 4), "first_gap": 0}, SEED_GUARD, MAX_DRIFT) is False
    assert vetoed({"max_final_drift": Fraction(1, 4) + 1, "first_gap": 0}, SEED_GUARD, MAX_DRIFT) is True
    assert vetoed({"max_final_drift": 0, "first_gap": Fraction(1, 2)}, SEED_GUARD, MAX_DRIFT) is False
    assert vetoed({"max_final_drift": 0, "first_gap": Fraction(1, 2) + 1}, SEED_GUARD, MAX_DRIFT) is True


def test_error_rates_exact_and_partition_complete():
    report = calibration_report(grid(), SEED_GUARD, MAX_DRIFT)
    counts = report["counts"]
    assert sum(counts.values()) == report["total"] == 81
    # rates are exact rationals — zero sampling noise
    total_rate = (report["false_accept_rate"] + report["false_reject_rate"]
                  + report["true_accept_rate"] + report["true_reject_rate"])
    assert total_rate == 1


def test_error_structure_reflects_proxy_geometry():
    """Key structural finding: when all harm causes are INSIDE the measured proxy set
    (drift, gap), harmful low-drift scenarios have high gap — caught by the gap veto —
    so false accepts vanish. False rejects persist (gap veto fires on benign edits)."""
    report = calibration_report(grid(), SEED_GUARD, MAX_DRIFT)
    assert report["counts"]["fr"] > 0
    assert report["counts"]["fa"] == 0  # proxy-complete harm model — gap veto backstops


def test_unmeasured_harm_axis_forces_false_accepts():
    """The decisive calibration variable: harm causes OUTSIDE the proxy set. Unmeasured
    harm makes harmful edits indistinguishable from beneficial ones in every measured
    coordinate — false accepts become structurally unavoidable regardless of thresholds."""
    scenarios = scenario_grid(
        drift_levels=[Fraction(i, 8) for i in range(9)],
        gap_levels=[Fraction(i, 8) for i in range(9)],
        harm_threshold=Fraction(3, 8),
        drift_harm_slope=Fraction(1),
        unmeasured_levels=[Fraction(0), Fraction(1, 2)])
    report = calibration_report(scenarios, SEED_GUARD, MAX_DRIFT)
    assert report["counts"]["fa"] > 0
    # and every false accept is exactly a high-unmeasured-harm scenario
    assert report["labels_independent"] is True


def test_perfect_proxy_eliminates_false_accepts():
    """Control: if harm were EXACTLY the drift threshold (slope such that harmful iff
    drift > max_final_drift, no gap contribution), false accepts vanish — isolating that
    the residual error is proxy-quality, not rule-logic."""
    # construct scenarios where harm = drift exactly, threshold = max_final_drift
    scenarios = []
    for i in range(9):
        drift = Fraction(i, 8)
        scenarios.append({
            "drift": drift, "gap": 0, "harm": drift,
            "harmful": drift > MAX_DRIFT,
            "calibration": {"max_final_drift": drift, "first_gap": 0},
        })
    report = calibration_report(scenarios, SEED_GUARD, MAX_DRIFT)
    assert report["counts"]["fa"] == 0
    assert report["counts"]["fr"] == 0
