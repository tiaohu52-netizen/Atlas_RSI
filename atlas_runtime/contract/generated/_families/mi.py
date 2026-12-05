# py-generated: 由 scripts/gen_python_contract.py 从 `atlas schema --list` 生成，不要手改
"""契约分片 · family=mi。

由 scripts/gen_python_contract.py 生成：一个 family 一片。
条目形如 (序号, 键, 值)：序号是条目在来源输出里的原始位置；
聚合器按序号归并，因此键顺序与来源输出逐项一致（与 family 的字典序无关）。
"""
from __future__ import annotations

SCHEMA_IDS_ENTRIES = (
    (481, "mi_request", "atlas.mi_request/2"),
    (482, "mi", "atlas.mi/1"),
)

ARTIFACT_IDS_ENTRIES = (
    (404, ("mi", 1), "atlas.mi/1"),
    (405, ("mi_request", 2), "atlas.mi_request/2"),
)

ARTIFACT_ID_STATES_ENTRIES = (
    (404, ("mi", 1), "current"),
    (405, ("mi_request", 2), "current"),
)
