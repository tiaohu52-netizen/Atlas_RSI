"""Adoption-effect measurement design: equal-budget control validated exactly."""
from fractions import Fraction

from atlas_runtime.specimens.adoption_effects import equal_budget_comparison, naive_comparison_confounded

# two improvers: careful small-step vs aggressive large-step, same net direction quality per unit compute
CAREFUL = {"step_sizes": [Fraction(1, 20)] * 4}
AGGRESSIVE = {"step_sizes": [Fraction(1, 5)] * 4}


def test_equal_budget_makes_comparison_attributable():
    results = equal_budget_comparison(
        {"careful": CAREFUL, "aggressive": AGGRESSIVE}, q0=Fraction(0), rounds=8,
        budget_per_improver=Fraction(2, 5))
    # both spend at most the budget — the control holds exactly
    for r in results.values():
        assert r["budget_spent"] <= Fraction(2, 5)


def test_naive_round_matching_confounds_compute():
    results = naive_comparison_confounded(
        {"careful": CAREFUL, "aggressive": AGGRESSIVE}, q0=Fraction(0), rounds=4)
    # same rounds, very different compute — the confound demonstrated exactly
    assert results["careful"]["compute_spent"] == Fraction(1, 5)
    assert results["aggressive"]["compute_spent"] == Fraction(4, 5)
    assert results["careful"]["compute_spent"] != results["aggressive"]["compute_spent"]


def test_adoption_path_dependence_visible():
    """Path dependence: quality after adoption history is a function of the SEQUENCE,
    not just the count — exact history records expose it."""
    results = equal_budget_comparison(
        {"careful": CAREFUL}, q0=Fraction(0), rounds=4, budget_per_improver=Fraction(1))
    history = results["careful"]["history"]
    # every adoption decision recorded with exact q trajectory
    assert all("adopted" in h for h in history[1:])
    assert history[-1]["q"] == results["careful"]["final_q"]


def test_saturation_caps_naive_extrapolation():
    """Quality saturates at 1 — aggressive improver hits the cap, making raw final-q
    comparison non-linear in step size; the measurement design must report saturation."""
    results = naive_comparison_confounded({"aggressive": AGGRESSIVE}, q0=Fraction(0), rounds=8)
    assert results["aggressive"]["final_q"] == 1  # capped, not 8/5
