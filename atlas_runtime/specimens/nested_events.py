"""Nested-structure events: the exact finite-state boundary, and bounded-depth compilation.

Unbounded nesting (balanced parentheses and kin) is mathematically beyond finite-state
events — no DFA recognizes them, so the exact DP machinery cannot price them. This is
not an implementation gap but a theorem.

The productive boundary: BOUNDED depth nesting IS finite-state (state = stack content,
bounded memory), and compiles into the same exact DP engine — the same pattern as
counting events. The compiler here emits DFA transitions for depth-bounded balancedness
events; the depth bound is part of the event specification, honestly declared, and the
excess-nesting behavior is explicit (reject vs overflow-fail closed).

Semantic classes:
  * balanced(open, close, max_depth) — nesting never exceeds depth, ends fully closed
  * prefix-balanced variant: never negative, end anywhere within depth (not required here)
"""

def compile_balanced_event(alphabet, open_token, close_token, max_depth):
    """Compile depth-bounded balancedness to DFA transitions.

    States 0..max_depth = current nesting depth; the event accepts iff every prefix
    stays within [0, max_depth] and the final depth is exactly 0."""
    if open_token not in alphabet or close_token not in alphabet:
        raise ValueError("tokens outside alphabet")
    if open_token == close_token:
        raise ValueError("open and close must differ")
    transitions = []
    for depth in range(max_depth + 1):
        for token in alphabet:
            if token == open_token:
                nxt = depth + 1
            elif token == close_token:
                nxt = depth - 1
            else:
                nxt = depth
            if 0 <= nxt <= max_depth:
                transitions.append({"state": depth, "token": token, "next": nxt})
    return {
        "states": list(range(max_depth + 1)),
        "initial": 0,
        "accept": [0],       # accept = fully closed at sequence end
        "transitions": transitions,
        "semantics": {
            "kind": "balanced", "open": open_token, "close": close_token,
            "max_depth": max_depth,
            "boundary": "depth-exceeding or negative-depth prefixes have no transition — fail closed",
            "theorem": "unbounded nesting is not finite-state; the depth bound is part of the honest event specification",
        },
    }


def brute_force_balanced(alphabet, open_token, close_token, max_depth, horizon):
    """Exhaustive semantic truth: enumerate all sequences, evaluate balancedness directly."""
    results = {}

    def evaluate(seq):
        depth = 0
        for token in seq:
            if token == open_token:
                depth += 1
            elif token == close_token:
                depth -= 1
            if depth < 0 or depth > max_depth:
                return False
        return depth == 0

    def recurse(prefix):
        if len(prefix) == horizon:
            results[tuple(prefix)] = evaluate(prefix)
            return
        for token in alphabet:
            recurse(prefix + [token])

    recurse([])
    return results
