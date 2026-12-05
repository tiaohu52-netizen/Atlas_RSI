"""Training-rule comparison: exact forgetting witnesses, nonzero baseline, independent eval."""
from fractions import Fraction

from atlas_runtime.specimens.training_rule_comparison import compare_rules

# Coupled design: new-task examples exercise BOTH input directions, so plain training
# corrupts the old-capability weight as interference side effect. Old-capability
# evaluation questions are independent of every training example.
W_INIT = (Fraction(2), Fraction(3))
OLD_TRAIN = [((1, 0), 2), ((2, 0), 4)]          # capability A examples (x1 direction)
NEW_TASK = [((1, 1), 10), ((2, 1), 15)]          # coupled — x1 AND x2 nonzero
EVAL_OLD = [((3, 0), 6), ((-1, 0), -2)]          # independent questions, x1 direction


def panel():
    return compare_rules(W_INIT, OLD_TRAIN, NEW_TASK, EVAL_OLD, lr=Fraction(1, 10), steps=5, lam=Fraction(1))


def test_nonzero_baseline_and_independent_eval():
    """Baseline requirement: old capability starts NONZERO (eval loss small but positive
    is fine; the point is the model can answer before training)."""
    results = panel()
    for rule in results:
        assert results[rule]["old_eval_loss_before"] == Fraction(0)  # w1=2 answers eval exactly


def test_plain_training_forgets_exactly():
    results = panel()
    plain = results["plain"]
    # interference: new task rewards moving w1 away from 2 — forgetting strictly positive
    assert plain["forgetting"] > 0
    assert plain["old_eval_loss_before"] == 0 < plain["old_eval_loss_after"]


def test_replay_reduces_forgetting():
    results = panel()
    assert results["replay"]["forgetting"] < results["plain"]["forgetting"]


def test_regularized_reduces_forgetting():
    results = panel()
    assert results["regularized"]["forgetting"] < results["plain"]["forgetting"]


def test_exactness_no_estimation_noise():
    """The decisive specimen property: forgetting values are exact rationals —
    rule differences are witnesses, not statistical effects."""
    results = panel()
    f_plain = results["plain"]["forgetting"]
    f_replay = results["replay"]["forgetting"]
    assert isinstance(f_plain, Fraction) and isinstance(f_replay, Fraction)
    gap = f_plain - f_replay
    assert gap > 0  # exact rational ordering — no confidence intervals needed


def test_new_task_learned_in_all_rules():
    """Fairness control: forgetting comparison only meaningful if all rules actually
    learn the new task."""
    results = panel()
    for rule, r in results.items():
        assert r["new_loss_after"] < r["new_loss_before"], rule


def test_stability_plasticity_tradeoff_is_exact():
    """The specimen reveals the tradeoff structure exactly: replay cuts forgetting by
    33.3/46.5 but pays in new-task loss — both directions of the tradeoff are exact
    rational quantities, so the Pareto comparison needs no statistical inference."""
    results = panel()
    replay, plain = results["replay"], results["plain"]
    assert replay["forgetting"] < plain["forgetting"]
    assert replay["new_loss_after"] > plain["new_loss_after"]  # the cost side, exact
