# -*- coding: utf-8 -*-
"""折叠 #4：目标旧快照读不了必须中止合并，不能当它不存在。"""
from __future__ import annotations

from atlas_runtime.commands.merge_snapshot import MergeSnapshotArgs, main


def _snapshot(root, key, value):
    from atlas_runtime.contract import Bundle, Caliber, Provenance, Snapshot

    snap = Snapshot(str(root), snapshot_id=str(root.name), model={"name": "unit"})
    snap.put(Bundle(key=key, value=value, kind="scalar", unit="probability",
                    caliber=Caliber(estimator="unit", rowset="unit", n=1,
                                    aggregation="mean_over_positions", scope="n/a"),
                    provenance=Provenance(script="unit"), meta={}))
    snap.save()
    return snap


def test_merge_aborts_when_existing_target_snapshot_is_unreadable(tmp_path):
    out = tmp_path / "snap"
    out.mkdir()
    manifest = out / "manifest.json"
    payload = '{"schema": "atlas.snapshot/1", "bundles": '
    manifest.write_text(payload, encoding="utf-8")
    code = main(MergeSnapshotArgs(out=str(out), decl="", srcs=[]))
    assert code != 0
    assert manifest.read_text(encoding="utf-8") == payload


def test_merge_with_readable_target_keeps_existing_bundles(tmp_path):
    out = tmp_path / "out"
    src = tmp_path / "src"
    _snapshot(src, "readout.hit", 0.5)
    assert main(MergeSnapshotArgs(out=str(out), decl="", srcs=[str(src)])) == 0
    from atlas_runtime.contract import Snapshot

    assert "readout.hit" in Snapshot.load(str(out)).bundles
    assert main(MergeSnapshotArgs(out=str(out), decl="", srcs=[])) == 0
    assert "readout.hit" in Snapshot.load(str(out)).bundles
