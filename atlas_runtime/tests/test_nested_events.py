"""Nested events: exhaustive DFA-vs-bruteforce validation + boundary honesty."""
from itertools import product

from atlas_runtime.specimens.nested_events import brute_force_balanced, compile_balanced_event

ALPHABET = ["a", "(", ")"]


def run_dfa(compiled, seq):
    state = compiled["initial"]
    for token in seq:
        step = [t for t in compiled["transitions"] if t["state"] == state and t["token"] == token]
        if not step:
            return None  # fail-closed: no transition
        state = step[0]["next"]
    return state in compiled["accept"]


def test_exhaustive_depth2_horizon4():
    compiled = compile_balanced_event(ALPHABET, "(", ")", max_depth=2)
    truth = brute_force_balanced(ALPHABET, "(", ")", 2, 4)
    mismatches = []
    for seq, expected in truth.items():
        got = run_dfa(compiled, seq)
        if got is not None and got != expected:
            mismatches.append((seq, expected, got))
        if got is None and expected:
            mismatches.append((seq, expected, "fail-closed"))
    assert not mismatches, mismatches[:5]


def test_excess_nesting_fail_closed():
    """Depth-3 nesting with max_depth=2: no transition exists — the failure is explicit."""
    compiled = compile_balanced_event(ALPHABET, "(", ")", max_depth=2)
    assert run_dfa(compiled, ["(", "(", "("]) is None


def test_unbalanced_end_rejected_not_accepted():
    compiled = compile_balanced_event(ALPHABET, "(", ")", max_depth=2)
    assert run_dfa(compiled, ["(", "a"]) is False  # depth 1 at end — not in accept
    assert run_dfa(compiled, ["(", ")"]) is True


def test_neutral_tokens_preserve_depth():
    compiled = compile_balanced_event(ALPHABET, "(", ")", max_depth=2)
    assert run_dfa(compiled, ["a", "a", "a"]) is True  # never opened, ends closed at 0


def test_negative_depth_fail_closed():
    compiled = compile_balanced_event(ALPHABET, "(", ")", max_depth=2)
    assert run_dfa(compiled, [")"]) is None  # close before open — no transition


def test_unbounded_is_theorem_not_gap():
    compiled = compile_balanced_event(ALPHABET, "(", ")", max_depth=4)
    assert "not finite-state" in compiled["semantics"]["theorem"]
