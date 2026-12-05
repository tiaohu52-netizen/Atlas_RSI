import os
import json
from pathlib import Path

from atlas_runtime import adapters
from atlas_runtime.measure import REGISTRY
from atlas_runtime.schema import ROOT_SCHEMA_IDS, load_root_schema, validate_root


def test_root_component_index_schema_snapshot_validates_fixture_shape():
    schema = load_root_schema("component_index")
    assert schema["title"] == "ComponentIndex"
    doc = {"schema": ROOT_SCHEMA_IDS["component_index"], "id": "fixture", "components": []}
    assert validate_root("component_index", doc) == []


def test_root_component_index_rejects_missing_identity():
    assert validate_root("component_index", {"components": []})
def test_adapter_available_uses_component_index_shape():
    rows = adapters.available()
    assert rows
    for row in rows:
        assert row["schema"] == "atlas.component_index/1"
        assert {"id", "kind", "name", "origin", "status", "synthetic", "capabilities", "extensions"} <= set(row)
        assert row["kind"] == "adapter"
        assert row["origin"] == "declared"
        assert row["extensions"]["adapter"]["name"] == row["name"]
    stateful = next(row for row in rows if row["name"] == "stateful")
    assert stateful["synthetic"] is True
    assert stateful["capabilities"] == {"readout": True, "reset": True}


def test_measure_registry_self_index_is_machine_readable():
    rows = REGISTRY.self_index()
    assert rows
    assert {row["name"] for row in rows} == set(REGISTRY.names())
    assert all(row["kind"] == "measure" and row["status"] == "ready" for row in rows)
    assert all(row["extensions"]["measure"]["computes"] in REGISTRY.names() for row in rows)


def test_component_index_fixture_is_valid_json():
    path = Path(__file__).parents[1] / "fixtures" / "component_index.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    from atlas_runtime.contract.generated import schema_id

    kind = schema_id("component_index")
    # 信封与条目同一个注册 kind（`atlas.self_index/1` 已退役：没有 Rust 契约 ⇒ 校验整体落空）
    assert doc["schema"] == kind
    assert doc.get("id"), "契约 ComponentIndex 必填 id"
    assert all(item["schema"] == kind for item in doc["components"])


def _atlas_bin():
    import os
    root = Path(__file__).resolve().parents[2]
    return os.environ.get("ATLAS_BIN") or str(root / "target" / "debug" / ("atlas.exe" if os.name == "nt" else "atlas"))


def test_worker_self_index_envelope_passes_atlas_check(tmp_path):
    """Python 产的组件索引信封必须过 Rust 的字段级校验（不是"因为 id 没人认得所以不校验"）。

    这是把 `atlas.self_index/1` 并到注册 kind 的全部理由：自造 id 让 `atlas check` 整体跳过，
    于是缺 `id`、缺 `version` 这类契约违背一直没人发现。
    """
    import os
    import subprocess

    bin_path = _atlas_bin()
    if not os.path.isfile(bin_path):
        import pytest

        pytest.skip("没有 target/debug/atlas；先 `cargo build --bin atlas`")
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
    import atlas_worker

    doc = atlas_worker.self_index()
    path = tmp_path / "worker_self_index.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    proc = subprocess.run([bin_path, "check", str(path), "--json"],
                          capture_output=True, text=True)
    report = json.loads(proc.stdout)
    assert report["ok"] is True, "Python 信封未通过 Rust 契约校验：%s" % report
    assert any(item["name"] == "contract:component_index" and item["ok"]
               for item in report["checks"]), "必须真的按 component_index 校验，而不是跳过"


def test_every_index_record_carries_contract_identity():
    """ComponentRecord 必填 id + version：`component check-index` 按 version 比对漂移。"""
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
    from worker_protocol import operation_index

    rows = list(REGISTRY.self_index()) + list(operation_index()) + list(adapters.available())
    assert rows
    for row in rows:
        assert row.get("id") and row.get("version"), "记录缺契约必填项：%s" % row
