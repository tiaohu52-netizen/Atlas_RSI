# py-generated: 由 scripts/gen_python_contract.py 从 `atlas schema --list` 生成，不要手改
"""契约分片 · family=errorbudget。

由 scripts/gen_python_contract.py 生成：一个 family 一片。
条目形如 (序号, 键, 值)：序号是条目在来源输出里的原始位置；
聚合器按序号归并，因此键顺序与来源输出逐项一致（与 family 的字典序无关）。
"""
from __future__ import annotations

SCHEMA_IDS_ENTRIES = (
    (685, "error_budget_randomized_request", "atlas.error_budget_randomized_request/1"),
    (686, "error_budget_randomized", "atlas.error_budget_randomized/1"),
)

ARTIFACT_IDS_ENTRIES = (
    (205, ("error_budget_randomized", 1), "atlas.error_budget_randomized/1"),
    (206, ("error_budget_randomized_request", 1), "atlas.error_budget_randomized_request/1"),
)

ARTIFACT_ID_STATES_ENTRIES = (
    (205, ("error_budget_randomized", 1), "current"),
    (206, ("error_budget_randomized_request", 1), "current"),
)
