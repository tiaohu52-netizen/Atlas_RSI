# py-generated: 由 scripts/gen_python_contract.py 从 `atlas schema --list` 生成，不要手改
"""契约分片 · family=task。

由 scripts/gen_python_contract.py 生成：一个 family 一片。
条目形如 (序号, 键, 值)：序号是条目在来源输出里的原始位置；
聚合器按序号归并，因此键顺序与来源输出逐项一致（与 family 的字典序无关）。
"""
from __future__ import annotations

SCHEMA_IDS_ENTRIES = (
    (528, "agent_task", "atlas.agent_task/1"),
    (529, "task_answer_request", "atlas.task_answer_request/1"),
    (530, "task_answer", "atlas.task_answer/1"),
    (531, "task_compare_request", "atlas.task_compare_request/1"),
    (532, "task_comparison", "atlas.task_comparison/1"),
)

ARTIFACT_IDS_ENTRIES = (
    (18, ("agent_task", 1), "atlas.agent_task/1"),
    (745, ("task_answer", 1), "atlas.task_answer/1"),
    (746, ("task_answer_request", 1), "atlas.task_answer_request/1"),
    (747, ("task_compare_request", 1), "atlas.task_compare_request/1"),
    (748, ("task_comparison", 1), "atlas.task_comparison/1"),
)

ARTIFACT_ID_STATES_ENTRIES = (
    (18, ("agent_task", 1), "current"),
    (745, ("task_answer", 1), "current"),
    (746, ("task_answer_request", 1), "current"),
    (747, ("task_compare_request", 1), "current"),
    (748, ("task_comparison", 1), "current"),
)
