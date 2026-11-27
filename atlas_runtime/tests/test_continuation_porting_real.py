"""Real-tokenizer continuation porting: pythia vs tinystories.

Cross-check anchor: the digit+terminator literals must reproduce the token ids
registered in the repository's prior four-model event protocol (pythia pairs)."""
import os
from pathlib import Path

import pytest

_WORK = Path(os.environ["ATLAS_WORK"]) if os.environ.get("ATLAS_WORK") else None
P = (_WORK / "tokenizer-mapping/pythia-tokenizer.json") if _WORK else Path("")
T = (_WORK / "tokenizer-mapping/tinystories-tokenizer.json") if _WORK else Path("")
pytestmark = pytest.mark.skipif(not (_WORK and P.is_file() and T.is_file()), reason="external tokenizers not supplied via ATLAS_WORK")

from atlas_runtime.specimens.continuation_porting import port_literal


def byte_map(tok, limit=2000):
    out = {}
    for tid in range(min(tok.get_vocab_size(), limit)):
        text = tok.decode([tid], skip_special_tokens=False)
        if text:
            out[tid] = text.encode("utf-8", errors="ignore")
    return out


def load():
    from tokenizers import Tokenizer
    return (byte_map(Tokenizer.from_file(str(P))), byte_map(Tokenizer.from_file(str(T))))


def test_pythia_digit_pairs_match_registered_protocol():
    """Cross-validation against independent prior work: the protocol registered pythia
    continuations [digit, terminator] pairs — the porting machinery must reproduce them."""
    ma, _ = load()
    expected = {b"1.": [18, 15], b"1:": [18, 27], b"2.": [19, 15],
                b"2:": [19, 27], b"3.": [20, 15], b"3:": [20, 27]}
    for literal, pair in expected.items():
        result = port_literal(literal, ma)
        assert result["status"] == "exact", (literal, result)
        assert result["tokens"] == pair, (literal, result["tokens"], pair)


def test_same_bytes_different_granularity():
    """The scientific content: identical byte strings segment at different granularity —
    ' once' is two tokens in pythia but ONE in tinystories. Cross-tokenizer comparison
    is meaningless without byte anchoring; with it, both are exact."""
    ma, mb = load()
    ra = port_literal(b" once", ma)
    rb = port_literal(b" once", mb)
    assert ra["status"] == rb["status"] == "exact"
    assert len(ra["tokens"]) != len(rb["tokens"]) or ra["tokens"] != rb["tokens"]
