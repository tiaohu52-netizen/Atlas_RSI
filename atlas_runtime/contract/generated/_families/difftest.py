# py-generated: 由 scripts/gen_python_contract.py 从 `atlas schema --list` 生成，不要手改
"""契约分片 · family=difftest。

由 scripts/gen_python_contract.py 生成：一个 family 一片。
条目形如 (序号, 键, 值)：序号是条目在来源输出里的原始位置；
聚合器按序号归并，因此键顺序与来源输出逐项一致（与 family 的字典序无关）。
"""
from __future__ import annotations

SCHEMA_IDS_ENTRIES = (
    (427, "difftest_request", "atlas.difftest_request/2"),
    (428, "difftest", "atlas.difftest/1"),
)

ARTIFACT_IDS_ENTRIES = (
    (188, ("difftest", 1), "atlas.difftest/1"),
    (189, ("difftest_request", 2), "atlas.difftest_request/2"),
)

ARTIFACT_ID_STATES_ENTRIES = (
    (188, ("difftest", 1), "current"),
    (189, ("difftest_request", 2), "current"),
)
