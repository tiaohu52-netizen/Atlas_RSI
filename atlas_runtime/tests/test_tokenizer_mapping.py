"""Cross-tokenizer mapping validation on synthetic tokenizers with constructed truth."""
from atlas_runtime.specimens.tokenizer_mapping import (
    compare_positions, map_position, segment, synchronization_points,
)

# Two synthetic tokenizers with different segmentation granularities.
# A: character-level-ish; B: word-ish multi-byte tokens.
TOK_A = [b"a", b"b", b"c", b" ", b"d"]
TOK_B = [b"ab", b"cd", b" ", b"a", b"b", b"c", b"d"]
TEXT = b"ab cd"


def test_segmentation_byte_spans_correct():
    spans_a = segment(TEXT, TOK_A)
    assert [(s, e) for _, s, e in spans_a] == [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)]
    spans_b = segment(TEXT, TOK_B)
    assert [(s, e) for _, s, e in spans_b] == [(0, 2), (2, 3), (3, 5)]


def test_exact_position_at_shared_boundary():
    # byte 2 is a boundary in BOTH tokenizers (end of "ab") — a synchronization point
    result = compare_positions(TEXT, TOK_A, TOK_B, 2)
    assert result["status"] == "exact"
    assert result["error_bound_bytes"] == 0
    assert result["position_a"]["token_index"] == 2  # after 'a','b' in A
    assert result["position_b"]["token_index"] == 1  # after 'ab' in B


def test_intra_token_position_carries_honest_error_bound():
    # byte 1 is a boundary in A but inside token "ab" in B
    result = compare_positions(TEXT, TOK_A, TOK_B, 1)
    assert result["status"] == "bounded"
    assert result["position_a"]["status"] == "exact"
    assert result["position_b"]["status"] == "intra_token"
    assert result["error_bound_bytes"] == 2  # the full byte length of "ab"


def test_synchronization_points_exactly_enumerated():
    sync = synchronization_points(segment(TEXT, TOK_A), segment(TEXT, TOK_B))
    # boundaries A: {0,1,2,3,4,5}, boundaries B: {0,2,3,5} — shared: {0,2,3,5}
    assert sync == [0, 2, 3, 5]


def test_unencodable_fails_closed():
    assert segment(b"x", TOK_A) is None  # byte outside both vocabularies: honest failure
    result = compare_positions(b"x", TOK_A, TOK_B, 0)
    assert result["status"] == "unencodable"
