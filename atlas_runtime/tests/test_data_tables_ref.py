"""data_tables.ref()：名单在数据里、引用惰性、缺表不出空表。

守住 W5 数据化的三条纪律：
  * 模块级构造引用时不读数据文件（S3 导入无副作用）；
  * 首次使用才按声明的容器种类还原原常量语义；
  * 表或键缺失 ⇒ MissingTable，绝不留空表冒充「没有这个名字」。
"""
from __future__ import annotations

import json

import pytest

from atlas_runtime import data_tables


@pytest.fixture()
def tables(tmp_path, monkeypatch):
    doc = {
        "source": "test fixture",
        "tables": {
            "states": {"kind": "tuple", "value": ["ready", "missing", "undetermined"]},
            "labels": {"kind": "list", "value": ["a", "b", "c"]},
            "flags": {"kind": "set", "value": ["x", "y"]},
            "order": {"kind": "dict", "value": {"first": 0, "second": 1}},
        },
    }
    (tmp_path / "protocol_tables.json").write_text(
        json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setenv("ATLAS_DATA_TABLES", str(tmp_path))
    monkeypatch.setattr(data_tables, "DATA_DIR", str(tmp_path))
    data_tables.reset_cache()
    yield
    data_tables.reset_cache()


def test_reference_is_lazy_until_first_use(tables, tmp_path):
    ref = data_tables.ref("protocol_tables", "states", kind="tuple")
    (tmp_path / "protocol_tables.json").unlink()          # 构造之后才删：证明此前没读过
    data_tables.reset_cache()
    with pytest.raises(data_tables.MissingTable):
        list(ref)


def test_container_kinds_keep_original_semantics(tables):
    states = data_tables.ref("protocol_tables", "states", kind="tuple")
    labels = data_tables.ref("protocol_tables", "labels", kind="list")
    flags = data_tables.ref("protocol_tables", "flags", kind="set")
    order = data_tables.ref("protocol_tables", "order", kind="dict")
    assert list(states) == ["ready", "missing", "undetermined"]
    assert "ready" in states and len(states) == 3 and states[0] == "ready"
    assert labels == ["a", "b", "c"] and labels + ["d"] == ["a", "b", "c", "d"]
    assert flags == {"x", "y"}
    assert order["second"] == 1 and "first" in order


def test_missing_key_is_an_error_not_an_empty_table(tables):
    with pytest.raises(data_tables.MissingTable):
        list(data_tables.ref("protocol_tables", "absent", kind="tuple"))


def test_project_vocabulary_is_actually_in_data():
    states = data_tables.ref("worker_protocol", "value_states", kind="tuple")
    assert "undetermined" in states
    assert "error" in states
