"""Counting-event compiler: semantic criteria beyond hand-writable finite-state rules.

Bounded-horizon counting is finite-state IN PRINCIPLE — but no one hand-writes a correct
12-state comparison automaton, and the finite-state event machinery's validation shows
hand-written tables are exactly where errors enter. The semantic criteria this compiles:

  * exactly(S, k)      — tokens from set S appear exactly k times within the horizon
  * at_least(S, k)     — appear k or more times
  * at_most(S, k)      — appear at most k times
  * margin(A, B, d)    — count(A) - count(B) >= d (comparison counting, the genuinely
                         painful case: state space is the difference track)

The compiler emits a standard transition table for the existing exact event machinery —
the acceptance semantics stay exactly the DP's, no new evaluation logic appears here.
"""
from fractions import Fraction


def compile_counting(spec, alphabet_size):
    """Compile a counting specification to a finite-state transition table."""
    kind = spec["kind"]
    if kind in ("exactly", "at_least", "at_most"):
        tokens = set(spec["tokens"])
        k = spec["count"]
        if not 0 <= k or type(k) != int:
            raise ValueError("count must be a nonnegative integer")
        if any(type(t) != int or t < 0 or t >= alphabet_size for t in tokens):
            raise ValueError("counted tokens must be inside the alphabet")
        cap = k if kind != "at_most" else k + 1
        states = {}
        accepting = []
        for count in range(cap + 2):
            name = f"c{count}"
            rules = []
            hit = min(count + 1, cap + 1)
            states[name] = {"default": name, "rules": [{"tokens": sorted(tokens), "to": f"c{hit}"}]}
        if kind == "exactly":
            accepting = [f"c{k}"]
        elif kind == "at_least":
            accepting = [f"c{count}" for count in range(k, cap + 2)]
        else:
            accepting = [f"c{count}" for count in range(0, k + 1)]
        # at_least: once count reaches k every continuation accepts — merge into accepting sink semantics
        if kind == "at_least":
            for count in range(k, cap + 2):
                states[f"c{count}"]["rules"] = [{"tokens": sorted(tokens), "to": f"c{count}"}]
        return {"initial": "c0", "accepting": accepting, "transitions": states}
    if kind == "margin":
        a_tokens, b_tokens = set(spec["a"]), set(spec["b"])
        if a_tokens & b_tokens:
            raise ValueError("margin token sets must be disjoint — a shared token makes the difference undefined")
        d = spec["difference"]
        horizon = spec["horizon"]
        states = {}
        accepting = []
        span = range(-horizon, horizon + 1)
        for diff in span:
            name = f"d{diff:+d}"
            clampled = {}
            rules = []
            destinations = {}
            for token_set, delta in ((a_tokens, 1), (b_tokens, -1)):
                target = max(-horizon, min(horizon, diff + delta))
                destinations.setdefault(f"d{target:+d}", set()).update(token_set)
            states[name] = {"default": name,
                            "rules": [{"tokens": sorted(tokens), "to": to} for to, tokens in sorted(destinations.items())]}
            if diff >= d:
                accepting.append(name)
        return {"initial": "d+0", "accepting": accepting, "transitions": states}
    raise ValueError(f"unknown counting kind {kind!r}")


def brute_force_check(spec, alphabet_size, horizon):
    """Ground truth by enumeration: fraction of sequences satisfying the semantic criterion
    directly — the compiler's output is validated against this, never trusted by construction."""
    from itertools import product
    kind = spec["kind"]
    satisfied = []
    for seq in product(range(alphabet_size), repeat=horizon):
        if kind in ("exactly", "at_least", "at_most"):
            count = sum(1 for t in seq if t in set(spec["tokens"]))
            ok = (count == spec["count"] if kind == "exactly"
                  else count >= spec["count"] if kind == "at_least"
                  else count <= spec["count"])
        else:
            diff = sum(1 for t in seq if t in set(spec["a"])) - sum(1 for t in seq if t in set(spec["b"]))
            ok = diff >= spec["difference"]
        if ok:
            satisfied.append(seq)
    return satisfied
