# py-generated: 由 scripts/gen_python_contract.py 从 `atlas schema --list` 生成，不要手改
"""契约分片 · family=inquiry。

由 scripts/gen_python_contract.py 生成：一个 family 一片。
条目形如 (序号, 键, 值)：序号是条目在来源输出里的原始位置；
聚合器按序号归并，因此键顺序与来源输出逐项一致（与 family 的字典序无关）。
"""
from __future__ import annotations

SCHEMA_IDS_ENTRIES = (
    (557, "inquiry", "atlas.inquiry/1"),
    (558, "inquiry_plan", "atlas.inquiry_plan/1"),
    (559, "inquiry_answer", "atlas.inquiry_answer/1"),
    (560, "inquiry_request", "atlas.inquiry_request/1"),
    (561, "operation_catalog", "atlas.operation_catalog/1"),
)

ARTIFACT_IDS_ENTRIES = (
    (312, ("inquiry", 1), "atlas.inquiry/1"),
    (313, ("inquiry_answer", 1), "atlas.inquiry_answer/1"),
    (314, ("inquiry_plan", 1), "atlas.inquiry_plan/1"),
    (315, ("inquiry_request", 1), "atlas.inquiry_request/1"),
    (478, ("operation_catalog", 1), "atlas.operation_catalog/1"),
)

ARTIFACT_ID_STATES_ENTRIES = (
    (312, ("inquiry", 1), "current"),
    (313, ("inquiry_answer", 1), "current"),
    (314, ("inquiry_plan", 1), "current"),
    (315, ("inquiry_request", 1), "current"),
    (478, ("operation_catalog", 1), "current"),
)
