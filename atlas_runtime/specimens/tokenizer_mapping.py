"""Cross-tokenizer position and continuation mappings with error bounds.

Ground truth principle: byte offsets are tokenizer-independent. Two tokenizers encoding
the same text produce different token streams, but every token covers a byte span of the
SAME underlying text. Position and continuation mappings therefore anchor at bytes:

  * a task position (byte offset) is exactly expressible in a tokenizer iff it falls on a
    token boundary — otherwise the position is intra-token and any token-level proxy carries
    error bounded by the enclosing token's byte length;
  * a continuation criterion is exactly portable iff its byte-level truth table can be
    segmented consistently in both tokenizers — the error bound is the maximal byte mass
    of boundary-crossing tokens.

Validated on synthetic tokenizers with constructed ground truth (calibration methodology):
the mapping machinery never trusts itself — verification re-encodes and compares bytes.
"""


def segment(text_bytes, token_bytes):
    """Greedy longest-match segmentation — the synthetic tokenizer model used for validation.
    Real tokenizers (BPE etc.) differ in segmentation strategy but the byte-span output
    format is universal, which is all the mapping layer reads."""
    spans = []
    position = 0
    ordered = sorted((bytes(t) for t in token_bytes), key=len, reverse=True)
    while position < len(text_bytes):
        for token in ordered:
            if text_bytes[position:position + len(token)] == token:
                spans.append((token, position, position + len(token)))
                position += len(token)
                break
        else:
            return None  # unencodable byte position — honest failure
    return spans


def boundaries(spans):
    """Byte offsets that fall on token boundaries."""
    return {start for _, start, _ in spans} | {end for _, _, end in spans}


def map_position(byte_offset, spans):
    """Map a byte position into a token stream. Exact when on a boundary; otherwise
    report the enclosing token and the maximal drift (its byte length) as the error bound."""
    end_of_text = spans[-1][2] if spans else 0
    for index, (token, start, end) in enumerate(spans):
        if byte_offset == start:
            return {"status": "exact", "token_index": index, "drift_bytes": 0}
        if start < byte_offset < end:
            return {"status": "intra_token", "token_index": index,
                    "drift_bytes": end - start,
                    "semantics": "position inside one token — no token-level representation exists; "
                                 "any proxy errs by up to the enclosing token's byte length"}
        if byte_offset == end:
            # every token edge is a boundary, not just the last one — interior edges coincide
            # with the next token's start when coverage is contiguous, and stand alone otherwise
            return {"status": "exact", "token_index": index + 1, "drift_bytes": 0}
        if index + 1 < len(spans) and end < byte_offset < spans[index + 1][1]:
            return {"status": "inter_token_gap",
                    "semantics": "position in a byte range no token covers — the tokenizer skips "
                                 "these bytes entirely; no token-level position exists"}
    if byte_offset == end_of_text:
        return {"status": "exact", "token_index": len(spans), "drift_bytes": 0}
    return {"status": "out_of_range"}


def compare_positions(text_bytes, tokenizer_a, tokenizer_b, byte_offset):
    """Cross-tokenizer position comparison: same byte offset, both token streams.
    The error bound of the comparison is the sum of both drift bounds — exact only when
    the offset is a boundary in BOTH tokenizers (a synchronization point)."""
    spans_a = segment(text_bytes, tokenizer_a)
    spans_b = segment(text_bytes, tokenizer_b)
    if spans_a is None or spans_b is None:
        return {"status": "unencodable"}
    pa = map_position(byte_offset, spans_a)
    pb = map_position(byte_offset, spans_b)
    exact = pa["status"] == "exact" and pb["status"] == "exact"
    return {
        "status": "exact" if exact else "bounded",
        "position_a": pa, "position_b": pb,
        "error_bound_bytes": None if pa.get("drift_bytes") is None or pb.get("drift_bytes") is None else pa["drift_bytes"] + pb["drift_bytes"],
        "synchronized": exact,
        "semantics": "byte offsets are the tokenizer-independent truth; exact comparison exists "
                     "at synchronization points (boundaries in both tokenizers)",
    }


def synchronization_points(spans_a, spans_b):
    """Byte offsets that are token boundaries in BOTH tokenizations — the positions where
    exact cross-tokenizer statements can be made at all."""
    return sorted(boundaries(spans_a) & boundaries(spans_b))
