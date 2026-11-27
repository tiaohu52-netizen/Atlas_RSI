"""干预几何提取：零前向、只读模块树、缺失保持缺失。"""
from __future__ import annotations

import json
from pathlib import Path

from atlas_runtime import api


def test_synth_dense_geometry_extracts_attention_and_mlp():
    doc = api.geometry("synth:dense")
    assert doc["schema"] == "atlas.intervention_geometry/1"
    assert doc["model"] == "synth-dense"
    assert len(doc["layers"]) == 2
    for layer in doc["layers"]:
        attention = layer["attention"]
        assert attention["module"] == f"model.layers.{layer['index']}.self_attn"
        assert attention["o_proj"] == f"model.layers.{layer['index']}.self_attn.o_proj"
        assert attention["n_heads"] == 4
        assert attention["n_kv_heads"] == 2
        assert attention["head_dim"] == 8
        assert attention["output_width"] == 32
        assert layer["mlp"]["width"] == 32
    assert doc["meta"]["skipped"] == []


def test_geometry_is_deterministic_and_writes_an_artifact(tmp_path):
    first = api.geometry("synth:dense")
    second = api.geometry("synth:dense")
    assert first == second

    api.geometry("synth:dense", out=str(tmp_path))
    path = Path(tmp_path) / "intervention_geometry.json"
    assert path.exists()
    stored = json.loads(path.read_text(encoding="utf-8"))
    assert stored["layers"][0]["attention"]["head_dim"] == 8
