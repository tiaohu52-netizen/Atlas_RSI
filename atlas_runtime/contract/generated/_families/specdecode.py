# py-generated: 由 scripts/gen_python_contract.py 从 `atlas schema --list` 生成，不要手改
"""契约分片 · family=specdecode。

由 scripts/gen_python_contract.py 生成：一个 family 一片。
条目形如 (序号, 键, 值)：序号是条目在来源输出里的原始位置；
聚合器按序号归并，因此键顺序与来源输出逐项一致（与 family 的字典序无关）。
"""
from __future__ import annotations

SCHEMA_IDS_ENTRIES = (
    (838, "acceptance_profile", "atlas.acceptance_profile/1"),
    (839, "acceptance_request", "atlas.acceptance_request/1"),
    (840, "acceptance_reading", "atlas.acceptance_reading/1"),
    (841, "draft_divergence", "atlas.draft_divergence/1"),
    (842, "draft_divergence_reading", "atlas.draft_divergence_reading/1"),
    (843, "window_impact", "atlas.window_impact/1"),
)

ARTIFACT_IDS_ENTRIES = (
    (1, ("acceptance_profile", 1), "atlas.acceptance_profile/1"),
    (2, ("acceptance_reading", 1), "atlas.acceptance_reading/1"),
    (3, ("acceptance_request", 1), "atlas.acceptance_request/1"),
    (197, ("draft_divergence", 1), "atlas.draft_divergence/1"),
    (198, ("draft_divergence_reading", 1), "atlas.draft_divergence_reading/1"),
    (879, ("window_impact", 1), "atlas.window_impact/1"),
)

ARTIFACT_ID_STATES_ENTRIES = (
    (1, ("acceptance_profile", 1), "current"),
    (2, ("acceptance_reading", 1), "current"),
    (3, ("acceptance_request", 1), "current"),
    (197, ("draft_divergence", 1), "current"),
    (198, ("draft_divergence_reading", 1), "current"),
    (879, ("window_impact", 1), "current"),
)
