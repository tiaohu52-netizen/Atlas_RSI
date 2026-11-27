import json
from pathlib import Path

from examples.continuation_event_research import exhaustive


def test_exhaustive_event_intervals_match_independent_oracle_and_sealed_counts():
    counts=exhaustive()
    fixture=Path(__file__).resolve().parents[2]/"fixtures"/"specimen_lab"/"evidence"/"continuation-event-exhaustive.json"
    assert counts==json.loads(fixture.read_text(encoding="utf-8"))