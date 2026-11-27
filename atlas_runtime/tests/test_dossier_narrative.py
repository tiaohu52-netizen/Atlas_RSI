"""E2 regression: the narrative quotes source numbers verbatim and never invents them."""

import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

_WORK = Path(os.environ["ATLAS_WORK"]) if os.environ.get("ATLAS_WORK") else None
DOSSIER = (_WORK / "panopticon-20261125/dossier.json") if _WORK else Path("")
MATRIX = (_WORK / "panopticon-20261125/matrix/matrix.json") if _WORK else Path("")
pytestmark = pytest.mark.skipif(not (_WORK and DOSSIER.is_file() and MATRIX.is_file()), reason="external panopticon evidence not supplied via ATLAS_WORK")


def test_narrative_quotes_exact_source_numbers():
    from examples.dossier_narrative import render
    dossier = json.loads(DOSSIER.read_text(encoding="utf8"))
    matrix = json.loads(MATRIX.read_text(encoding="utf8"))
    text = render(dossier, matrix)
    evidence = matrix["matrix"]["replay_against_mpf_truth"]["evidence"]
    assert f"{evidence['max_abs_error']:.3e}" in text
    interior = matrix["matrix"]["interior_approximation"]["evidence"]
    assert f"{interior['median']:.4g}" in text
    # the interior caveat is mandatory: approximation must never read as equivalence
    assert "这是近似不是等价" in text
    # mechanism statements come from construction-time propositions
    assert "精确零依赖轴" in text
    assert "knobs[3]" in text


def test_narrative_is_deterministic_and_carries_verdict():
    from examples.dossier_narrative import render
    dossier = json.loads(DOSSIER.read_text(encoding="utf8"))
    matrix = json.loads(MATRIX.read_text(encoding="utf8"))
    first, second = render(dossier, matrix), render(dossier, matrix)
    assert first == second
    summary = matrix["summary"]
    assert f"通过 {summary['passed']}" in first
    assert summary["verdict"] in first
