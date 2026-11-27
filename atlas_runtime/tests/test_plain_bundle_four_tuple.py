"""Synthetic worker producer carries the two conditional four-tuple slots.

The real probes still do not fill reference/uncertainty; the synthetic surface
declares them as External sources (no invented numeric bounds). These tests pin
the wire path, not a measurement.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from worker_protocol import plain_bundle  # noqa: E402


def test_plain_bundle_carries_external_reference_and_uncertainty():
    doc = plain_bundle(
        "synthetic.demo",
        1.0,
        reference={"kind": "external", "source": "synthetic:fixture", "meta": {}},
        uncertainty={"kind": "external", "source": "synthetic:fixture", "meta": {}},
    )
    assert doc["reference"]["kind"] == "external"
    assert doc["uncertainty"]["kind"] == "external"
    assert doc["reference"]["source"] == "synthetic:fixture"


def test_plain_bundle_omits_absent_slots():
    doc = plain_bundle("synthetic.demo", 1.0)
    assert "reference" not in doc
    assert "uncertainty" not in doc
    assert "provenance" not in doc
    partial = plain_bundle("synthetic.demo", 1.0, provenance={"snapshot_id": "local"})
    assert partial["provenance"] == {"snapshot_id": "local"}
