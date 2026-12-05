# py-generated: 由 scripts/gen_python_contract.py 从 `atlas schema --list` 生成，不要手改
"""契约分片 · family=localrad。

由 scripts/gen_python_contract.py 生成：一个 family 一片。
条目形如 (序号, 键, 值)：序号是条目在来源输出里的原始位置；
聚合器按序号归并，因此键顺序与来源输出逐项一致（与 family 的字典序无关）。
"""
from __future__ import annotations

SCHEMA_IDS_ENTRIES = (
    (311, "local_rademacher_request", "atlas.local_rademacher_request/1"),
    (312, "local_rademacher", "atlas.local_rademacher/1"),
    (313, "fast_rate_request", "atlas.fast_rate_request/1"),
    (314, "fast_rate_bound", "atlas.fast_rate_bound/1"),
    (315, "complexity_profile", "atlas.complexity_profile/1"),
)

ARTIFACT_IDS_ENTRIES = (
    (125, ("complexity_profile", 1), "atlas.complexity_profile/1"),
    (223, ("fast_rate_bound", 1), "atlas.fast_rate_bound/1"),
    (224, ("fast_rate_request", 1), "atlas.fast_rate_request/1"),
    (358, ("local_rademacher", 1), "atlas.local_rademacher/1"),
    (359, ("local_rademacher_request", 1), "atlas.local_rademacher_request/1"),
)

ARTIFACT_ID_STATES_ENTRIES = (
    (125, ("complexity_profile", 1), "current"),
    (223, ("fast_rate_bound", 1), "current"),
    (224, ("fast_rate_request", 1), "current"),
    (358, ("local_rademacher", 1), "current"),
    (359, ("local_rademacher_request", 1), "current"),
)
