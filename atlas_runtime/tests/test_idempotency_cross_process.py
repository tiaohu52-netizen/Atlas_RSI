import json
import os
import subprocess
import sys
from pathlib import Path

from atlas_runtime.specimens.idempotency import (
    certificate_digest,
    check_bridge_roundtrip_identity,
)

ROOT = Path(__file__).resolve().parents[2]

SCRIPT = """
import json, sys
from fractions import Fraction
sys.path.insert(0, sys.argv[1])
from atlas_runtime.specimens.idempotency import (
    certificate_digest,
    check_normal_form_idempotency,
    check_bridge_roundtrip_identity,
    check_projection_idempotency,
    classify_edit_operator_idempotency,
)

multi = {
    "format": "atlas-multilinear-specimen-v1",
    "axes": ["x", "y"],
    "terms": [
        {"axes": [], "coefficient": ["2", "1"]},
        {"axes": ["x"], "coefficient": ["3", "0"]},
        {"axes": ["y"], "coefficient": ["5", "-1"]},
        {"axes": ["x", "y"], "coefficient": ["7", "2"]},
    ],
    "readout": {"leaves": []},
    "reference": {"active": []},
}
reports = [
    check_normal_form_idempotency(num_variables=3, degree=2, seed=11, samples=6),
    check_bridge_roundtrip_identity(multi),
    classify_edit_operator_idempotency(multi, "projection", {"fixed": {"y": "3"}}),
    classify_edit_operator_idempotency(
        multi,
        "gradient_step",
        {"learning_rate": "1/10",
         "samples": [{"inputs": {"x": "1", "y": "0"}, "targets": ["10", "5"], "weight": "1"}]},
    ),
]
print(json.dumps([certificate_digest(report) for report in reports]))
"""


def test_digest_is_deterministic_in_process():
    multi = {
        "format": "atlas-multilinear-specimen-v1",
        "axes": ["x", "y"],
        "terms": [
            {"axes": [], "coefficient": ["2", "1"]},
            {"axes": ["x"], "coefficient": ["3", "0"]},
            {"axes": ["y"], "coefficient": ["5", "-1"]},
            {"axes": ["x", "y"], "coefficient": ["7", "2"]},
        ],
        "readout": {"leaves": []},
        "reference": {"active": []},
    }
    first = certificate_digest(check_bridge_roundtrip_identity(multi))
    second = certificate_digest(check_bridge_roundtrip_identity(multi))
    assert first == second
    assert len(first) == 64


def test_digest_matches_across_interpreter_hash_seeds(tmp_path):
    script = tmp_path / "digest_probe.py"
    script.write_text(SCRIPT, encoding="utf-8")
    digests = []
    for seed in ("0", "1", "2"):
        env = dict(os.environ, PYTHONHASHSEED=seed)
        completed = subprocess.run(
            [sys.executable, "-B", str(script), str(ROOT)],
            capture_output=True, text=True, env=env, check=True,
        )
        digests.append(json.loads(completed.stdout))
    assert digests[0] == digests[1] == digests[2]
    assert len(digests[0]) == 4
    assert all(len(item) == 64 for item in digests[0])