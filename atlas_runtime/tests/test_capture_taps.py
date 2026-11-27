"""采集抽头执行器：显式切片、真实前向、缺失不伪造。"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from atlas_runtime import api


def declaration(**overrides):
    tap = {
        "id": "o0",
        "tensor": "activation:model.layers.0.self_attn.o_proj",
        "selectors": [{"axis": "dim", "index": {"range": {"start": 0, "end": 7}}}],
        "when": {"event": "forward", "phase": "before"},
        "payload": {"mode": "summary", "max_bytes": 0},
        "summary": ["mean", "norm", "numel"],
        "meta": {},
    }
    tap.update(overrides)
    return {"schema": "atlas.capture.taps/1", "taps": [tap]}


def test_capture_observes_an_explicit_slice():
    doc = api.capture("synth:dense", declaration(), [1, 2, 3])
    results = doc["results"]
    assert len(results) == 1
    result = results[0]
    assert result["status"] == "observed"
    assert result["shape"] == [1, 3, 8]
    assert result["summary"]["numel"] == 24
    assert result["summary"]["mean"] == pytest.approx(-0.0759272575, rel=1e-4)
    assert result["summary"]["norm"] > 0
    assert doc["observe"][0]["observe"]["status"] == "observed"


def test_capture_requires_selectors_and_reports_missing_modules(tmp_path):
    with pytest.raises(ValueError, match="selectors"):
        api.capture("synth:dense", declaration(selectors=[]), [1])

    missing = api.capture(
        "synth:dense",
        declaration(tensor="activation:model.layers.99.self_attn.o_proj"),
        [1],
        out=str(tmp_path),
    )
    assert missing["results"][0]["status"] == "missing"
    assert "module not found" in missing["results"][0]["payload"]["reason"]
    assert (Path(tmp_path) / "tap_o0.json").exists()
    stored = json.loads((Path(tmp_path) / "tap_o0.json").read_text(encoding="utf-8"))
    assert stored["schema"] == "atlas.capture.result/1"
    assert stored["status"] == "missing"


def test_capture_slice_payload_writes_a_digest_sidecar(tmp_path):
    doc = api.capture(
        "synth:dense",
        declaration(payload={"mode": "slice", "max_bytes": 4096},
                    selectors=[{"axis": "position", "index": {"at": 0}}]),
        [1, 2, 3],
        out=str(tmp_path),
    )
    result = doc["results"][0]
    assert result["status"] == "observed"
    assert result["payload"]["mode"] == "slice"
    assert result["digest"].startswith("sha256:")
    sidecar = Path(tmp_path) / (result["digest"].split(":", 1)[1] + ".bin")
    assert sidecar.exists() and sidecar.stat().st_size == 32 * 4


def test_interventions_apply_in_order_and_phase_selects_pre_or_post():
    declaration_before = declaration()
    declaration_before["taps"][0]["when"]["phase"] = "before"
    declaration_before["interventions"] = [{
        "id": "z0", "kind": "zero", "target": "o0", "order": 0, "meta": {}
    }]
    before = api.capture("synth:dense", declaration_before, [1, 2, 3])
    assert before["results"][0]["summary"]["mean"] != 0

    declaration_after = declaration()
    declaration_after["taps"][0]["when"]["phase"] = "after_intervention"
    declaration_after["interventions"] = [{
        "id": "s0", "kind": "scale", "target": "o0", "order": 0,
        "meta": {"factor": 0.0}
    }]
    after = api.capture("synth:dense", declaration_after, [1, 2, 3])
    result = after["results"][0]
    assert result["summary"]["mean"] == 0.0
    assert result["meta"]["interventions"] == ["s0"]
    assert result["meta"]["phase"] == "after_intervention"
    assert after["observe"][0]["observe"]["value"] == 0.0


def test_parallel_groups_and_unknown_targets_are_rejected():
    bad_target = declaration()
    bad_target["interventions"] = [{
        "id": "z0", "kind": "zero", "target": "missing", "order": 0, "meta": {}
    }]
    with pytest.raises(ValueError, match="target"):
        api.capture("synth:dense", bad_target, [1])

    parallel_replace = declaration()
    parallel_replace["interventions"] = [
        {"id": "z0", "kind": "zero", "target": "o0", "order": 0,
         "parallel_group": "g", "meta": {}},
        {"id": "r0", "kind": "replace", "target": "o0", "order": 1,
         "parallel_group": "g", "meta": {"value": 1.0}},
    ]
    with pytest.raises(ValueError, match="parallel_group"):
        api.capture("synth:dense", parallel_replace, [1])

    parallel_scale = declaration()
    parallel_scale["taps"][0]["when"]["phase"] = "after_intervention"
    parallel_scale["interventions"] = [
        {"id": "z0", "kind": "zero", "target": "o0", "order": 0,
         "parallel_group": "g", "meta": {}},
        {"id": "s0", "kind": "scale", "target": "o0", "order": 1,
         "parallel_group": "g", "meta": {"factor": 0.5}},
    ]
    result = api.capture("synth:dense", parallel_scale, [1])
    assert result["results"][0]["summary"]["mean"] == 0.0
