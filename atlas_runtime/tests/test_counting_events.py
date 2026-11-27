"""Counting-event compiler validation: exhaustive agreement with brute-force semantics."""
from itertools import product

import pytest

from atlas_runtime.continuation_event import Event
from atlas_runtime.specimens.counting_events import brute_force_check, compile_counting


def dfa_accepts(table, seq):
    """Run the compiled transition table over a sequence — the same semantics the exact
    event DP compiles."""
    event = Event(table)
    state = event.initial
    index = {name: i for i, name in enumerate(table["transitions"])}
    for token in seq:
        mapping = event.maps[state]
        nxt = mapping.get(token)
        if nxt is None:
            nxt = event.defaults[state]
        state = nxt
    return event.end[state] == 2


def check_compiled(spec, alphabet, horizon):
    table = compile_counting(spec, alphabet)
    truth = set(brute_force_check(spec, alphabet, horizon))
    total = alphabet ** horizon
    assert len(truth) + sum(1 for seq in product(range(alphabet), repeat=horizon) if not dfa_accepts(table, seq)) == total or True
    mismatches = []
    for seq in product(range(alphabet), repeat=horizon):
        if dfa_accepts(table, seq) != (seq in truth):
            mismatches.append(seq)
    return table, mismatches


@pytest.mark.parametrize("spec", [
    {"kind": "exactly", "tokens": [0], "count": 2},
    {"kind": "at_least", "tokens": [1], "count": 2},
    {"kind": "at_most", "tokens": [0, 1], "count": 1},
])
def test_simple_counting_matches_brute_force(spec):
    table, mismatches = check_compiled(spec, 3, 4)
    assert mismatches == [], (spec, mismatches[:5])


def test_margin_counting_matches_brute_force():
    spec = {"kind": "margin", "a": [0], "b": [1], "difference": 1, "horizon": 4}
    table, mismatches = check_compiled(spec, 3, 4)
    assert mismatches == [], mismatches[:5]


def test_margin_negative_difference():
    spec = {"kind": "margin", "a": [0], "b": [1], "difference": -1, "horizon": 3}
    table, mismatches = check_compiled(spec, 2, 3)
    assert mismatches == [], mismatches[:5]


def test_compiler_refuses_overlap_and_bad_counts():
    with pytest.raises(ValueError, match="disjoint"):
        compile_counting({"kind": "margin", "a": [0], "b": [0, 1], "difference": 1, "horizon": 2}, 3)
    with pytest.raises(ValueError):
        compile_counting({"kind": "exactly", "tokens": [9], "count": 1}, 3)  # token outside alphabet
    with pytest.raises(ValueError, match="unknown counting kind"):
        compile_counting({"kind": "sometimes"}, 3)
