"""Regional operator composition regression: per-region answers + branch dependence."""
import os
import sys
from fractions import Fraction
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

_WORK = Path(os.environ["ATLAS_WORK"]) if os.environ.get("ATLAS_WORK") else None
ARTIFACT = (_WORK / "graded-architectures-20261125/models/graded.artifact") if _WORK else Path("")
pytestmark = pytest.mark.skipif(not (_WORK and ARTIFACT.is_file()), reason="external graded artifact not supplied via ATLAS_WORK")

TOKENS = [0, 1, 2, 3]
SHADOW = [Fraction(1, 3), Fraction(1, 7), Fraction(5, 11), Fraction(2, 5)]
# [0,1,2,3] certified planes at k1=0.7187 and 0.9600: boxes below the first plane
# and between the two planes are each strictly inside one region.
REGION_A = [(Fraction(7, 24), Fraction(3, 8)), (Fraction(1, 2), Fraction(3, 5)),
            (Fraction(5, 12), Fraction(1, 2)), (Fraction(3, 8), Fraction(1, 2))]
REGION_B = [(Fraction(7, 24), Fraction(3, 8)), (Fraction(4, 5), Fraction(9, 10)),
            (Fraction(5, 12), Fraction(1, 2)), (Fraction(3, 8), Fraction(1, 2))]


def test_cross_region_attribution_composition():
    from examples.exact_graph import Capture
    from examples.regional_operators import regional_attribution
    cap = Capture(ARTIFACT)
    # shadow k1=1/7 is inside neither box, but certified_sensitivity only needs the shadow
    # for branch capture — use per-region shadows strictly inside each box
    shadow_a = list(SHADOW); shadow_a[1] = Fraction(11, 20)  # k1=0.55 interior to region A
    shadow_b = list(SHADOW); shadow_b[1] = Fraction(17, 20)  # k1=0.85 interior to region B
    report = regional_attribution(cap, TOKENS, tuple(SHADOW),
                                  [(REGION_A, shadow_a), (REGION_B, shadow_b)], 3, 17)
    assert report["regions_queried"] == 2
    assert report["regions_certified"] == 2, [e["status"] for e in report["per_region"]]
    for entry in report["per_region"]:
        assert entry["region_certified"]
        for name in ("k0", "k1", "k2", "k3"):
            interval = entry["sensitivity"][name]
            assert interval["lower"] <= interval["upper"]
    # cross-region semantics present and honest
    assert "branch_dependence" in report["cross_region"]
    assert set(report["cross_region"]["sign_agreement"].keys()) == {"k0", "k1", "k2", "k3"}
    # the k1 sign must be determinable in at least one region for the test to be non-vacuous
    signs = [e["sensitivity"]["k1"] for e in report["per_region"]]
    assert any(s["lower"] > 0 or s["upper"] < 0 for s in signs), "vacuous: no certified sign anywhere"


def test_uncertified_region_fails_closed():
    from examples.exact_graph import Capture
    from examples.regional_operators import regional_attribution
    cap = Capture(ARTIFACT)
    # a box straddling the 0.7187 plane cannot certify as single-region
    straddling = [(Fraction(7, 24), Fraction(3, 8)), (Fraction(13, 20), Fraction(4, 5)),
                  (Fraction(5, 12), Fraction(1, 2)), (Fraction(3, 8), Fraction(1, 2))]
    shadow = list(SHADOW); shadow[1] = Fraction(3, 4)
    report = regional_attribution(cap, TOKENS, tuple(shadow), [straddling], 3, 17)
    assert report["regions_certified"] == 0
    assert report["per_region"][0]["region_certified"] is False
