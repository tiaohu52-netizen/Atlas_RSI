# py-generated: 由 scripts/gen_python_contract.py 从 `atlas schema --list` 生成，不要手改
"""契约分片 · family=selfmeasure。

由 scripts/gen_python_contract.py 生成：一个 family 一片。
条目形如 (序号, 键, 值)：序号是条目在来源输出里的原始位置；
聚合器按序号归并，因此键顺序与来源输出逐项一致（与 family 的字典序无关）。
"""
from __future__ import annotations

SCHEMA_IDS_ENTRIES = (
    (54, "observation_plan", "atlas.observation_plan/1"),
    (55, "declaration", "atlas.declaration/4"),
    (56, "declaration_inspection", "atlas.declaration_inspection/1"),
    (57, "plan_budget", "atlas.selfmeasure_plan_budget/1"),
)

ARTIFACT_IDS_ENTRIES = (
    (180, ("declaration", 3), "atlas.declaration/3"),
    (181, ("declaration", 4), "atlas.declaration/4"),
    (182, ("declaration_inspection", 1), "atlas.declaration_inspection/1"),
    (470, ("observation_plan", 1), "atlas.observation_plan/1"),
    (667, ("selfmeasure_plan_budget", 1), "atlas.selfmeasure_plan_budget/1"),
)

ARTIFACT_ID_STATES_ENTRIES = (
    (180, ("declaration", 3), "alias"),
    (181, ("declaration", 4), "current"),
    (182, ("declaration_inspection", 1), "current"),
    (470, ("observation_plan", 1), "current"),
    (667, ("selfmeasure_plan_budget", 1), "current"),
)
