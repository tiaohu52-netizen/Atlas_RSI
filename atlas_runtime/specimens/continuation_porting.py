"""Cross-tokenizer continuation-criteria porting with exactness analysis.

Bridge principle: byte-level criteria are the tokenizer-independent truth. A continuation
criterion expressed in tokenizer A's tokens decodes to byte patterns; porting means
re-expressing the same byte criterion over tokenizer B's tokens.

Exactness structure: tokens are emitted atomically — decisions exist only at token
boundaries. A byte-level criterion is exactly evaluable in B iff every accept/reject
decision point falls on B-token boundaries in every continuation. When the criterion
references intra-token byte positions, exactness fails and the error is bounded by the
byte mass of continuations whose decision depends on intra-token positions.

Construction here: fixed byte-string continuations (the common practical case — qualified
continuations are literal target strings). For a target byte string:
  * exact port: the string is a concatenation of whole B-tokens — the B-event is a
    token sequence, zero error;
  * partial port: the string ends mid-token — the B-event can only require the prefix
    tokens; acceptance mass then INCLUDES continuations completing differently, and the
    overcount is bounded by the probability mass of the ambiguous completions.
"""


def port_literal(target_bytes, token_byte_map):
    """Port a literal byte-string continuation into a tokenizer's token sequence.

    token_byte_map: {token_id: bytes} — the tokenizer's vocabulary as byte content.
    Returns the greedy longest-match decomposition, or the exact failure point."""
    ordered = sorted(token_byte_map.items(), key=lambda kv: len(kv[1]), reverse=True)
    sequence = []
    position = 0
    while position < len(target_bytes):
        for token_id, token_bytes in ordered:
            if target_bytes[position:position + len(token_bytes)] == token_bytes:
                sequence.append(token_id)
                position += len(token_bytes)
                break
        else:
            # no token starts exactly here — the target may end strictly inside a token:
            # the remaining bytes are a proper prefix of that token's byte content
            remainder = target_bytes[position:]
            covering = [(tid, tb) for tid, tb in token_byte_map.items()
                        if len(remainder) < len(tb) and tb[:len(remainder)] == remainder]
            if covering:
                tid, tb = covering[0]
                return {"status": "partial", "tokens": sequence,
                        "remainder_bytes": target_bytes[position:],
                        "covering_token": tid, "covering_token_bytes": tb,
                        "semantics": "target ends inside a token — exact token-level event impossible; "
                                     "requiring the covering token overaccepts completions"}
            return {"status": "unencodable", "tokens": sequence, "failure_byte": position,
                    "semantics": "byte position not coverable by any token — the continuation "
                                 "cannot be expressed in this tokenizer at all"}
    return {"status": "exact", "tokens": sequence, "semantics": "zero-error token sequence"}


def compare_literal_across(target_bytes, map_a, map_b):
    """The cross-tokenizer comparison for one literal continuation."""
    pa = port_literal(target_bytes, map_a)
    pb = port_literal(target_bytes, map_b)
    return {
        "target_bytes": list(target_bytes),
        "in_a": pa, "in_b": pb,
        "both_exact": pa["status"] == "exact" and pb["status"] == "exact",
        "semantics": "byte strings are the truth; each tokenizer either segments the target "
                     "exactly or carries the honestly-computed failure mode",
    }
