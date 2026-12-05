"""Machinery-level integration: counting events inside the exact probability DP.

The automaton-level validation proved the compiled tables implement the semantic criteria.
This level proves the COMPOSED machine: exact probability intervals from the DP collapse
to the brute-force weighted truth for a synthetic exact model."""
from fractions import Fraction
from itertools import product

from atlas_runtime.continuation_event import evaluate
from atlas_runtime.specimens.counting_events import brute_force_check, compile_counting

ALPHABET = 2
HORIZON = 4
# synthetic exact chain: constant conditional [1/3, 2/3] regardless of history
PROBS = [Fraction(1, 3), Fraction(2, 3)]


def read_pair(path):
    return (list(PROBS), list(PROBS))


def brute_probability(spec):
    table = compile_counting(spec, ALPHABET)
    satisfied = brute_force_check(spec, ALPHABET, HORIZON)
    total = Fraction(0)
    for seq in satisfied:
        weight = Fraction(1)
        for token in seq:
            weight *= PROBS[token]
        total += weight
    return total


def run_dp(spec):
    table = compile_counting(spec, ALPHABET)
    req = {"horizon": HORIZON, "node_budget": 500, "alphabet_size": ALPHABET,
           "stop_ids": [], "event": table}
    return evaluate(read_pair, req)


def test_exactly_counting_dp_matches_brute_force():
    spec = {"kind": "exactly", "tokens": [0], "count": 2}
    truth = brute_probability(spec)
    result = run_dp(spec)
    for arm in ("parent", "edited"):
        interval = result[arm]
        lo, hi = Fraction(interval["lower"]["fraction"]), Fraction(interval["upper"]["fraction"])
        assert lo <= truth <= hi, f"{arm}: truth {truth} outside [{lo}, {hi}]"
        assert lo == hi == truth, f"{arm}: full budget should collapse the interval exactly, got [{lo}, {hi}] vs {truth}"


def test_margin_counting_dp_matches_brute_force():
    spec = {"kind": "margin", "a": [0], "b": [1], "difference": 0, "horizon": HORIZON}
    truth = brute_probability(spec)
    result = run_dp(spec)
    for arm in ("parent", "edited"):
        interval = result[arm]
        lo, hi = Fraction(interval["lower"]["fraction"]), Fraction(interval["upper"]["fraction"])
        assert lo == hi == truth, f"{arm}: [{lo}, {hi}] vs brute truth {truth}"
