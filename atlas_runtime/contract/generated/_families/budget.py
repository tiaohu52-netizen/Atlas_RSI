# py-generated: 由 scripts/gen_python_contract.py 从 `atlas schema --list` 生成，不要手改
"""契约分片 · family=budget。

由 scripts/gen_python_contract.py 生成：一个 family 一片。
条目形如 (序号, 键, 值)：序号是条目在来源输出里的原始位置；
聚合器按序号归并，因此键顺序与来源输出逐项一致（与 family 的字典序无关）。
"""
from __future__ import annotations

SCHEMA_IDS_ENTRIES = (
    (536, "budget_problem", "atlas.budget_problem/1"),
    (537, "budget_item", "atlas.budget_item/1"),
    (538, "budget_solution", "atlas.budget_solution/1"),
)

ARTIFACT_IDS_ENTRIES = (
    (68, ("budget_item", 1), "atlas.budget_item/1"),
    (69, ("budget_problem", 1), "atlas.budget_problem/1"),
    (70, ("budget_solution", 1), "atlas.budget_solution/1"),
)

ARTIFACT_ID_STATES_ENTRIES = (
    (68, ("budget_item", 1), "current"),
    (69, ("budget_problem", 1), "current"),
    (70, ("budget_solution", 1), "current"),
)
