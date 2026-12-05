# -*- coding: utf-8 -*-
"""折叠 #2：manifest 存在但读不出来，不等于没有快照。"""
from __future__ import annotations

import json

import pytest

from atlas_runtime import api


def _declaration(target):
    doc = api.declare("hfcfg:llama", device="cpu")
    (target / "declaration.json").write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    return doc


def test_scene_raises_when_manifest_exists_but_is_unreadable(tmp_path):
    _declaration(tmp_path)
    (tmp_path / "manifest.json").write_text("{ truncated", encoding="utf-8")
    with pytest.raises(ValueError) as caught:
        api.scene(str(tmp_path))
    assert "manifest.json" in str(caught.value)


def test_scene_without_manifest_is_still_a_declaration_only_scene(tmp_path):
    _declaration(tmp_path)
    spec = api.scene(str(tmp_path))
    assert isinstance(spec, dict) and spec.get("instances")
