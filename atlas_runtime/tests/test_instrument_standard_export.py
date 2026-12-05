"""The F3 calibration standard artifact is the standard the gate builds.

The artifact is what the Rust side embeds and recomputes against, so the artifact has to
be the standard `build_standard()` builds, byte for byte in the canonical serialization.
The receipt the gate issues has to satisfy the same coverage rule the Rust side enforces.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from atlas_runtime.specimens.instrument_check import build_standard, certificate

ARTIFACT = Path(__file__).resolve().parent.parent / "data" / "f3_calibration_standard.json"


def test_the_artifact_is_the_standard_the_gate_builds():
    assert ARTIFACT.exists(), ARTIFACT
    assert json.loads(ARTIFACT.read_text(encoding="utf-8")) == build_standard()


def test_the_artifact_is_written_in_the_canonical_serialization():
    assert ARTIFACT.read_text(encoding="utf-8") == (
        json.dumps(build_standard(), indent=2, ensure_ascii=False) + "\n"
    )


def test_the_certificate_the_gate_issues_covers_every_placebo_question():
    receipt = certificate()
    readings = receipt["placebo_readings"]
    for question in build_standard()["truth"]["placebo_questions"]:
        assert any(
            key == question or key.endswith("/" + question) for key in readings
        ), (question, sorted(readings))


def test_the_certificate_the_gate_issues_names_the_standard_it_was_checked_against():
    receipt = certificate()
    standard = build_standard()
    assert receipt["standard_id"] == standard["standard_id"]
    assert receipt["truth_digest"] == standard["truth_digest"]
