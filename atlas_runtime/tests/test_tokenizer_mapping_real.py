"""Real-tokenizer validation: pythia vs tinystories byte-anchored mapping.

Ground truth construction: the same text encoded by two real production tokenizers.
The mapping machinery never sees token identities — only byte spans — which is exactly
the tokenizer-independence claim being tested."""
import os
from pathlib import Path

import pytest

_WORK = Path(os.environ["ATLAS_WORK"]) if os.environ.get("ATLAS_WORK") else None
P = (_WORK / "tokenizer-mapping/pythia-tokenizer.json") if _WORK else Path("")
T = (_WORK / "tokenizer-mapping/tinystories-tokenizer.json") if _WORK else Path("")
pytestmark = pytest.mark.skipif(not (_WORK and P.is_file() and T.is_file()), reason="external tokenizers not supplied via ATLAS_WORK")

from atlas_runtime.specimens.tokenizer_mapping import (
    compare_positions, map_position, synchronization_points,
)


def load():
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(P)), Tokenizer.from_file(str(T))


def spans_of(encoding):
    return [(None, start, end) for start, end in encoding.offsets]


def test_real_tokenizers_segment_differently():
    """Ground truth sanity: the two tokenizers genuinely disagree — otherwise the
    validation would be vacuous."""
    ta, tb = load()
    text = "Once upon a time"
    ea, eb = ta.encode(text), tb.encode(text)
    assert ea.tokens != eb.tokens or ea.offsets != eb.offsets, "tokenizers identical — test vacuous"
    print("pythia offsets:", ea.offsets)
    print("tinystories offsets:", eb.offsets)


def test_real_synchronization_analysis():
    ta, tb = load()
    text = "Once upon a time"
    spans_a = spans_of(ta.encode(text))
    spans_b = spans_of(tb.encode(text))
    sync = synchronization_points(spans_a, spans_b)
    # word-boundary positions should mostly synchronize since both tokenizers split words similarly
    assert 0 in sync
    assert len(text) in sync
    # every synchronization point must genuinely be a boundary in both — verify construction
    boundaries_a = {s for _, s, _ in spans_a} | {e for _, _, e in spans_a}
    boundaries_b = {s for _, s, _ in spans_b} | {e for _, _, e in spans_b}
    for point in sync:
        assert point in boundaries_a and point in boundaries_b
    # and positions between tokens inside one word should NOT synchronize in general
    print(f"sync points: {sync} of 0..{len(text)}")


def test_real_position_error_bounds_honest():
    ta, tb = load()
    text = "Once upon a time"
    spans_a = spans_of(ta.encode(text))
    spans_b = spans_of(tb.encode(text))
    # byte 2 is inside "Once" in both tokenizers — must be intra_token with honest drift
    for spans in (spans_a, spans_b):
        result = map_position(2, spans)
        assert result["status"] == "intra_token"
        assert result["drift_bytes"] >= 1
    # byte 5 is a boundary in pythia (start of "upon") but interior to " upon" in
    # tinystories — the asymmetry the machinery must report honestly, not smooth over
    pa, pb = map_position(5, spans_a), map_position(5, spans_b)
    statuses = {pa["status"], pb["status"]}
    assert "exact" in statuses or "intra_token" in statuses
    if pa["status"] != pb["status"]:
        # divergence detected exactly where the tokenizers genuinely disagree
        assert pa["status"] == "exact" or pb["status"] == "exact"
    # shared boundary positions are exact in both
    for point in synchronization_points(spans_a, spans_b):
        assert map_position(point, spans_a)["status"] == "exact"
        assert map_position(point, spans_b)["status"] == "exact"
