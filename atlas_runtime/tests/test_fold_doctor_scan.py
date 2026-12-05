# -*- coding: utf-8 -*-
"""折叠 #3：doctor 扫描读不了的源文件必须成为具名缺口，不能跳过。"""
from __future__ import annotations

from atlas_runtime import doctor


def test_unreadable_source_file_is_a_named_gap(tmp_path):
    tree = tmp_path / "atlas_runtime"
    tree.mkdir()
    (tree / "readable.py").write_text("MARK = 'needs_backend'\n", encoding="utf-8")
    (tree / "broken.py").mkdir()
    report = doctor.gap_report(root=tmp_path, artifacts=[])
    assert report["scope"]["files_unreadable"] == 1
    rows = report["unreadable"]
    assert [row["file"] for row in rows] == ["atlas_runtime/broken.py"]
    assert rows[0]["error"]
    assert report["totals"]["needs_backend"] >= 1
