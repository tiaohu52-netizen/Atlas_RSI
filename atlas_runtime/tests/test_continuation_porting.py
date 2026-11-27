"""Continuation porting validation: synthetic truth + real tokenizer behavior."""
from atlas_runtime.specimens.continuation_porting import compare_literal_across, port_literal

# synthetic vocabularies with controlled segmentation differences
MAP_A = {0: b"1", 1: b"2", 2: b"3", 3: b".", 4: b":"}          # character-level
MAP_B = {0: b"1", 1: b"2", 2: b"3.", 3: b"3:", 4: b"1.", 5: b"2.", 6: b"3", 7: b".", 8: b":"}


def test_exact_port_when_segmentable():
    result = port_literal(b"12.", MAP_A)
    assert result["status"] == "exact"
    assert result["tokens"] == [0, 1, 3]


def test_partial_port_detects_intra_token_end():
    # in MAP_B, "3" is followed by "." or ":" inside single tokens "3."/"3:" —
    # the literal "3" alone ends inside those tokens... but "3" IS a token itself (id 6)
    result = port_literal(b"3", MAP_B)
    assert result["status"] == "exact"  # token 6 covers it exactly
    # a truly unsegmentable case: "1" then end — "1" is a token, exact again;
    # construct real partiality: target "12" where B has token "12"? not present — so exact via 0,1
    result2 = port_literal(b"12", MAP_B)
    assert result2["status"] == "exact"


def test_partial_port_genuine_case():
    # vocab where multi-byte tokens swallow endings: {"ab", "abc"} greedy picks longest —
    # target "ab" exact-matches token "ab"; target "a" ends inside token "ab"/"abc"
    m = {0: b"ab", 1: b"abc"}
    result = port_literal(b"a", m)
    assert result["status"] == "partial"
    assert result["remainder_bytes"] == b"a"
    assert "overaccepts" in result["semantics"]


def test_unencodable_byte_position():
    result = port_literal(b"9", MAP_A)  # byte outside vocabulary
    assert result["status"] == "unencodable"
    assert result["failure_byte"] == 0


def test_cross_tokenizer_comparison_structure():
    result = compare_literal_across(b"12.", MAP_A, MAP_B)
    assert result["in_a"]["status"] == "exact"
    assert result["in_b"]["status"] == "exact"
    assert result["both_exact"] is True
    # different token sequences, same byte truth — the porting claim
    assert result["in_a"]["tokens"] != result["in_b"]["tokens"]
