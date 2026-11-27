# py-generated: 由 scripts/gen_python_contract.py 从 `atlas schema --list` 生成，不要手改
"""生成契约：schema id、required 字段与顶层属性名（唯一来源 = `atlas` 二进制）。

契约来自 Rust 类型，由 `atlas schema` 导出。修改类型后重新生成 Python 定义。
PY-7（Python 不手写 schema、不自定版本号）。改契约请改 Rust 类型并重新生成，不要改本文件。
"""
from __future__ import annotations

import json
import os

SOURCE_COMMAND = "atlas schema --list"
VERSIONS_COMMAND = "atlas schema --versions"

from .schema_ids import SCHEMA_IDS
from .artifact_ids import ARTIFACT_IDS
from .artifact_states import ARTIFACT_ID_STATES
from .runtime_kinds import RUNTIME_KINDS


#: kind -> {title, required, properties} 的表放在同目录的 contract_shape.json 里，
#: 不内联成 3000 行 Python 字面量（PY-10 针对的是人写的巨石文件，生成物也不该
#: 把数据当代码塞进模块）。加载是惰性的：不查形状就不读那个文件。
SHAPE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "contract_shape.json")

_shape_cache = None


def _shape_table():
    """惰性加载生成的形状表。"""
    global _shape_cache
    if _shape_cache is None:
        with open(SHAPE_FILE, encoding='utf-8') as handle:
            _shape_cache = json.load(handle)
    return _shape_cache


class _ShapeTable(dict):
    """向后兼容 `SCHEMA_SHAPE[kind]` 的写法，但数据来自 JSON 文件。"""

    def __getitem__(self, key):
        return _shape_table()[key]

    def get(self, key, default=None):
        return _shape_table().get(key, default)

    def __contains__(self, key):
        return key in _shape_table()

    def __iter__(self):
        return iter(_shape_table())

    def keys(self):
        return _shape_table().keys()

    def items(self):
        return _shape_table().items()


SCHEMA_SHAPE = _ShapeTable()


def schema_id(kind: str) -> str:
    """这个 kind 的契约 id；未知 kind 抛 KeyError（不返回默认值，也不猜版本）。"""
    return SCHEMA_IDS[kind]


def artifact_id(name: str, version: int) -> str:
    """按 (名称, 版本) 取契约 id。

    只有 Rust 注册表登记过的组合才取到值；没登记过抛 KeyError——不在 Python 拼
    `atlas.<name>/<version>`，也不把未知折成当前版本。
    """
    return ARTIFACT_IDS[(name, version)]


def kind_for_schema(schema: str) -> str:
    """契约 id -> kind；不在注册表里的 id 抛 KeyError。"""
    for known, sid in SCHEMA_IDS.items():
        if sid == schema:
            return known
    raise KeyError("未知契约 id %r" % schema)


def required_fields(kind: str) -> list:
    """生成 schema 声明的必填字段；没有该 kind 的形状时抛 KeyError。"""
    return list(SCHEMA_SHAPE[kind]["required"])


def nested_shape(kind: str, definition: str) -> dict:
    """Return the generated field shape for a Rust schema definition."""
    return SCHEMA_SHAPE[kind]["definitions"][definition]
