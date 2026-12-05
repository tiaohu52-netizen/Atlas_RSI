"""Convergence law consistency test (P1 evidence level).

Law: for parallel-plane region decomposition at bisection depth d with P distinct
certified planes, the uncertified boundary volume is bounded by P * 2^-d (slab upper
bound). The measured boundary volume is (exhausted boxes) * 2^(-4d) since each
depth-d box in the 4-dim unit hypercube has volume 2^(-4d). Consistency requires:

    exhausted * 2^(-4d) <= P * 2^-d      (for sequences with P > 0)

This test locks the analytic law against the measured regional atlas. It is a
consistency gate, not a proof: it can catch a violated bound but the bound's
soundness rests on the parallel-plane structure theorem (32-fold confirmed).
"""
import json
import os
from pathlib import Path

import pytest

_WORK = Path(os.environ["ATLAS_WORK"]) if os.environ.get("ATLAS_WORK") else None
ATLAS_PATH = str(_WORK / "panopticon-20261125/regional-atlas.json") if _WORK else ""
CONSTANTS_PATH = str(_WORK / "panopticon-20261125/certified-constants.jsonl") if _WORK else ""
REASON = "regional atlas or certified constants batch output not supplied via ATLAS_WORK"


def _load_plane_counts():
    """Distinct certified plane count per sequence, clustered by bracket overlap."""
    counts = {}
    if not os.path.exists(CONSTANTS_PATH):
        return counts
    for line in open(CONSTANTS_PATH, encoding="utf-8"):
        row = json.loads(line)
        key = str(row["tokens"]).replace(" ", "")
        clusters = []
        for plane in row.get("planes", []):
            lo, hi = (float(plane["bracket"][0]), float(plane["bracket"][1]))
            merged = False
            for cluster in clusters:
                if not (hi < cluster[0] or lo > cluster[1]):
                    cluster[0] = min(cluster[0], lo)
                    cluster[1] = max(cluster[1], hi)
                    merged = True
                    break
            if not merged:
                clusters.append([lo, hi])
        counts[key] = clusters
    return {seq: len(clusters) for seq, clusters in counts.items()}


@pytest.mark.skipif(not (os.path.exists(ATLAS_PATH) and os.path.exists(CONSTANTS_PATH)), reason=REASON)
def test_boundary_volume_within_analytic_upper_bound():
    atlas = json.load(open(ATLAS_PATH, encoding="utf-8"))
    depth = atlas["max_depth"]
    plane_counts = _load_plane_counts()
    assert plane_counts, "no certified planes in batch output"
    box_volume = 2.0 ** (-4 * depth)
    checked = 0
    for seq_key, entry in atlas["sequences"].items():
        key = seq_key.replace(" ", "")
        planes = plane_counts.get(key, 0)
        if planes == 0:
            continue
        measured_boundary = entry["exhausted"] * box_volume
        upper_bound = planes * 2.0 ** (-depth)
        assert measured_boundary <= upper_bound, (
            f"{seq_key}: measured boundary volume {measured_boundary:.3e} exceeds "
            f"analytic upper bound {upper_bound:.3e} (P={planes}, d={depth})"
        )
        checked += 1
    assert checked >= 3, f"only {checked} sequences with planes checked -- test not vacuous"


@pytest.mark.skipif(not os.path.exists(CONSTANTS_PATH), reason=REASON)
def test_plane_counts_match_known_panel():
    """Panel-level regression: distinct plane counts per sequence are locked."""
    counts = _load_plane_counts()
    expected = {
        "[0,1,2,3]": 2, "[0,0,0,0]": 1, "[15,15,15,15]": 2,
        "[1,2,4,8]": 2, "[31,30,29,28]": 4,
    }
    for key, want in expected.items():
        assert counts.get(key) == want, f"{key}: {counts.get(key)} distinct planes, expected {want}"
