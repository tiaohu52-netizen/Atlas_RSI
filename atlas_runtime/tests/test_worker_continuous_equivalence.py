"""Tests for AtlasContext native resource bridge, continuous equivalence worker, and specimen reports."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
WORK = Path(os.environ["ATLAS_WORK"]) if os.environ.get("ATLAS_WORK") else None
ARTIFACT = (WORK / "graded-architectures-20261125" / "models" / "graded.artifact") if WORK else None
for extra in (ROOT, ROOT / "python"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from atlas_runtime.native_context import AtlasContext, NativeStoreClient
from worker_protocol import schema_id


def test_native_store_client_and_artifact_ref_roundtrip(tmp_path: Path) -> None:
    store_dir = tmp_path / "store"
    ctx = AtlasContext(store_root=str(store_dir), workspace=str(ROOT))
    payload = {"schema": "atlas.continuous_equivalence_report/1", "action": "capture_forward", "precision": "P1"}
    digest = ctx.put_json(payload)
    assert digest.startswith("sha256:")
    hex_part = digest.split(":", 1)[1]
    obj_path = store_dir / "objects" / hex_part[:2] / hex_part
    assert obj_path.is_file()
    assert ctx.get_json(digest) == payload

    ref = ctx.artifact_ref(
        schema="atlas.continuous_equivalence_report/1",
        kind="continuous_equivalence_report",
        level="L2",
        precision="P1",
        value={"value": 42},
        run_id="run:continuous-1",
    )
    assert ref["schema"] == "atlas.continuous_equivalence_report/1"
    assert ref["level"] == "L2"
    assert ref["precision"] == "P1"
    assert ref["digest"].startswith("sha256:")
    ref_hex = ref["digest"].split(":", 1)[1]
    assert NativeStoreClient(store_dir).get_json(ref_hex) == {"value": 42}


def test_specimen_operator_typed_contract_and_store_persistence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import worker_op_specimen_operator as mod

    store_dir = tmp_path / "store"
    monkeypatch.setenv("ATLAS_STORE", str(store_dir))

    class FakeWorker:
        exit_code = 0
        _atlas_context = None

        def atlas_context(self) -> AtlasContext:
            if self._atlas_context is None:
                self._atlas_context = AtlasContext(store_root=str(store_dir), workspace=str(ROOT))
            return self._atlas_context

    base = {
        "format": "atlas-multilinear-specimen-v1",
        "axes": ["x", "y"],
        "terms": [
            {"axes": a, "coefficient": c}
            for a, c in [([], [2]), (["x"], [1]), (["y"], [3]), (["x", "y"], [5])]
        ],
        "readout": {"leaves": []},
        "reference": {"active": []},
    }
    req = {
        "op": "specimen_operator",
        "output_contract": schema_id("specimen_operator_report"),
        "persist_to_store": True,
        "source": base,
        "surrogate": base,
        "domain": [[], ["x"]],
        "operators": {"id": [{"probe": {"mask": [], "output": 0}}]},
        "steps": ["id"],
    }
    res = mod.op_specimen_operator(FakeWorker(), req)
    assert isinstance(res, list) and len(res) == 1
    assert "done" in res[0], res
    output = res[0]["done"]["output"]
    assert output["schema"] == schema_id("specimen_operator_report")
    envelope = output["value"]
    assert envelope["schema"] == schema_id("specimen_operator_report")
    assert "artifact_ref" in envelope
    ref = envelope["artifact_ref"]
    assert ref["schema"] == schema_id("specimen_operator_report")
    loaded = NativeStoreClient(store_dir).get_json(ref["digest"])
    assert "artifact_ref" not in loaded
    assert loaded["status"] == "transportable"


def test_continuous_equivalence_worker_on_graded_artifact(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    if ARTIFACT is None or not ARTIFACT.is_file():
        pytest.skip("graded artifact not supplied via ATLAS_WORK: %s" % (ARTIFACT,))
    artifact = ARTIFACT

    import worker_op_continuous_equivalence as mod

    store_dir = tmp_path / "store"
    monkeypatch.setenv("ATLAS_STORE", str(store_dir))

    class FakeWorker:
        exit_code = 0

        def atlas_context(self) -> AtlasContext:
            return AtlasContext(store_root=str(store_dir), workspace=str(ROOT))

    shadow = ["1/3", "1/7", "5/11", "2/5"]
    res = mod.op_continuous_equivalence(
        FakeWorker(),
        {
            "op": "continuous_equivalence",
            "action": "evaluate_box",
            "artifact_path": str(artifact),
            "tokens": [0, 1, 2, 3],
            "shadow": shadow,
            "box": [
                ["7/24", "3/8"],
                ["1/2", "3/5"],
                ["5/12", "1/2"],
                ["3/8", "1/2"],
            ],
            "persist_to_store": True,
        },
    )
    output = res[0]["done"]["output"]
    assert output["schema"] == schema_id("continuous_equivalence_report")
    report = output["value"]
    assert report["schema"] == schema_id("continuous_equivalence_report")
    assert report["precision"] == "P1"
    assert report["status"] == "certified"
    assert "artifact_ref" in report
    loaded = NativeStoreClient(store_dir).get_json(report["artifact_ref"]["digest"])
    assert loaded["status"] == "certified"

    reg = mod.op_continuous_equivalence(
        FakeWorker(),
        {
            "op": "continuous_equivalence",
            "action": "regional_attribution",
            "artifact_path": str(artifact),
            "tokens": [0, 1, 2, 3],
            "shadow": shadow,
            "regions": [
                {
                    "box": [["7/24", "3/8"], ["1/2", "3/5"], ["5/12", "1/2"], ["3/8", "1/2"]],
                    "shadow": ["1/3", "11/20", "5/11", "2/5"],
                },
                {
                    "box": [["7/24", "3/8"], ["4/5", "9/10"], ["5/12", "1/2"], ["3/8", "1/2"]],
                    "shadow": ["1/3", "17/20", "5/11", "2/5"],
                },
            ],
            "position": 3,
            "output_index": 17,
            "persist_to_store": True,
        },
    )[0]["done"]["output"]["value"]
    assert reg["regions_certified"] == 2
    assert "branch_dependence" in reg["cross_region"]
