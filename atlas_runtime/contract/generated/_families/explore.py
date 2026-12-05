# py-generated: 由 scripts/gen_python_contract.py 从 `atlas schema --list` 生成，不要手改
"""契约分片 · family=explore。

由 scripts/gen_python_contract.py 生成：一个 family 一片。
条目形如 (序号, 键, 值)：序号是条目在来源输出里的原始位置；
聚合器按序号归并，因此键顺序与来源输出逐项一致（与 family 的字典序无关）。
"""
from __future__ import annotations

SCHEMA_IDS_ENTRIES = (
    (186, "explore_readout", "atlas.explore_readout/1"),
    (187, "explore_delta", "atlas.explore_delta/1"),
    (188, "explore_delta_set", "atlas.explore_delta_set/1"),
    (189, "explore_relative", "atlas.explore_relative/1"),
    (190, "explore_sign_consistency", "atlas.explore_sign_consistency/1"),
)

ARTIFACT_IDS_ENTRIES = (
    (218, ("explore_delta", 1), "atlas.explore_delta/1"),
    (219, ("explore_delta_set", 1), "atlas.explore_delta_set/1"),
    (220, ("explore_readout", 1), "atlas.explore_readout/1"),
    (221, ("explore_relative", 1), "atlas.explore_relative/1"),
    (222, ("explore_sign_consistency", 1), "atlas.explore_sign_consistency/1"),
)

ARTIFACT_ID_STATES_ENTRIES = (
    (218, ("explore_delta", 1), "current"),
    (219, ("explore_delta_set", 1), "current"),
    (220, ("explore_readout", 1), "current"),
    (221, ("explore_relative", 1), "current"),
    (222, ("explore_sign_consistency", 1), "current"),
)
